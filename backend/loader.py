from __future__ import annotations

import os
import torch
import logging
import importlib

import backend.args
import huggingface_guess

from backend import memory_management
from backend.model_dtype_config import get_dtype_for_model, detect_model_type_from_filename
from backend.bnb_support import bnb_available, bnb_reason
from backend.quant_utils import restore_shapes, dequantize_bnb, normalize_keys, requantize_to_fp8, apply_weight_scales

from diffusers import DiffusionPipeline
from transformers import modeling_utils

from backend import memory_management
from backend.utils import read_arbitrary_config, load_torch_file, beautiful_print_gguf_state_dict_statics
from backend.state_dict import try_filter_state_dict, load_state_dict
from backend.operations import using_forge_operations
from backend.nn.vae import IntegratedAutoencoderKL
from backend.nn.clip import IntegratedCLIP
from backend.nn.unet import IntegratedUNet2DConditionModel

from backend.diffusion_engine.sd15 import StableDiffusion
from backend.diffusion_engine.sd20 import StableDiffusion2
from backend.diffusion_engine.sdxl import StableDiffusionXL, StableDiffusionXLRefiner
from backend.diffusion_engine.sd35 import StableDiffusion3
from backend.diffusion_engine.flux import Flux
from backend.diffusion_engine.chroma import Chroma


possible_models = [StableDiffusion, StableDiffusion2, StableDiffusionXLRefiner, StableDiffusionXL, StableDiffusion3, Chroma, Flux]


logging.getLogger("diffusers").setLevel(logging.ERROR)
dir_path = os.path.dirname(__file__)


def load_huggingface_component(guess, component_name, lib_name, cls_name, repo_path, state_dict):
    config_path = os.path.join(repo_path, component_name)

    if component_name in ['feature_extractor', 'safety_checker']:
        return None

    if lib_name in ['transformers', 'diffusers']:
        if component_name in ['scheduler']:
            cls = getattr(importlib.import_module(lib_name), cls_name)
            return cls.from_pretrained(os.path.join(repo_path, component_name))
        if component_name.startswith('tokenizer'):
            cls = getattr(importlib.import_module(lib_name), cls_name)
            comp = cls.from_pretrained(os.path.join(repo_path, component_name))
            comp._eventual_warn_about_too_long_sequence = lambda *args, **kwargs: None
            return comp
        if cls_name in ['AutoencoderKL']:
            # Try loading from models/VAE/ if state_dict is empty
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                vae_dir = os.path.join(os.path.dirname(dir_path), 'models', 'VAE')
                if os.path.isdir(vae_dir):
                    latent_channels = guess.unet_config.get('in_channels', 4)
                    path = _pick_vae(vae_dir, latent_channels)
                    if path:
                        state_dict = load_torch_file(path)
                        print(f'Loading VAE from: {path}')
            
            # Auto-download VAE if still missing ( gated by FORGE_ALLOW_DOWNLOAD )
            ALLOW_DOWNLOAD = os.environ.get('FORGE_ALLOW_DOWNLOAD', '0') != '0'
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                if not ALLOW_DOWNLOAD:
                    vae_dir = os.path.join(os.path.dirname(dir_path), 'models', 'VAE')
                    print('[loader] VAE not found. Set FORGE_ALLOW_DOWNLOAD=1 to enable auto-download.')
                    assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have VAE state dict!'
                else:
                    from backend.auto_download import auto_download_missing_components
                    print()
                    print('[AUTO] VAE not found. Attempting auto-download...')
                    success, msg = auto_download_missing_components(
                        state_dict_keys=[],
                        additional_modules=[],
                        interactive=False
                    )
                    if success:
                        print('[OK] VAE downloaded. Retrying load...')
                        vae_dir = os.path.join(os.path.dirname(dir_path), 'models', 'VAE')
                        latent_channels = guess.unet_config.get('in_channels', 4)
                        path = _pick_vae(vae_dir, latent_channels)
                        if path:
                            state_dict = load_torch_file(path)
                            print(f'Loading VAE from: {path}')
            
            assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have VAE state dict!'

            config = IntegratedAutoencoderKL.load_config(config_path)

            with using_forge_operations(device=memory_management.cpu, dtype=memory_management.vae_dtype()):
                model = IntegratedAutoencoderKL.from_config(config)

            if 'decoder.up_blocks.0.resnets.0.norm1.weight' in state_dict.keys(): #diffusers format
                state_dict = huggingface_guess.diffusers_convert.convert_vae_state_dict(state_dict)
            load_state_dict(model, state_dict, ignore_start='loss.')
            return model
        if component_name.startswith('text_encoder') and cls_name in ['CLIPTextModel', 'CLIPTextModelWithProjection']:
            # Try loading from models/CLIP/ if state_dict is empty (UNet-only models)
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                clip_dir = os.path.join(os.path.dirname(dir_path), 'models', 'CLIP')
                if os.path.isdir(clip_dir):
                    import safetensors.torch as st
                    for fname in os.listdir(clip_dir):
                        if fname.lower().endswith('.safetensors'):
                            fpath = os.path.join(clip_dir, fname)
                            try:
                                loaded = st.load_file(fpath)
                                if len(loaded) > 16:
                                    print(f'Loading CLIP from: {fpath} ({len(loaded)} keys)')
                                    state_dict = loaded
                                    break
                            except Exception as e:
                                print(f'Failed to load {fname}: {e}')
            
            # Auto-download CLIP if still missing ( gated by FORGE_ALLOW_DOWNLOAD )
            ALLOW_DOWNLOAD = os.environ.get('FORGE_ALLOW_DOWNLOAD', '0') != '0'
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                if not ALLOW_DOWNLOAD:
                    print('[loader] CLIP not found. Set FORGE_ALLOW_DOWNLOAD=1 to enable auto-download.')
                    assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have CLIP state dict!'
                else:
                    from backend.auto_download import auto_download_missing_components
                    print()
                    print('[AUTO] CLIP not found. Attempting auto-download...')
                    success, msg = auto_download_missing_components(
                        state_dict_keys=[],
                        additional_modules=[],
                        interactive=False
                    )
                    if success:
                        print('[OK] CLIP downloaded. Retrying load...')
                        import safetensors.torch as st
                        for fname in os.listdir(clip_dir):
                            if fname.lower().endswith('.safetensors'):
                                fpath = os.path.join(clip_dir, fname)
                                try:
                                    loaded = st.load_file(fpath)
                                    if len(loaded) > 16:
                                        print(f'Loading CLIP from: {fpath} ({len(loaded)} keys)')
                                        state_dict = loaded
                                        break
                                except:
                                    pass
            
            assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have CLIP state dict!'

            # Fix key prefixes: clip_l.safetensors uses 'text_model.*' but model expects 'transformer.text_model.*'
            fixed_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith('text_model.') and not k.startswith('text_model.embeddings.position_ids'):
                    fixed_state_dict['transformer.' + k] = v
                elif k == 'text_projection.weight':
                    fixed_state_dict['transformer.text_projection.weight'] = v
                else:
                    fixed_state_dict[k] = v
            state_dict = fixed_state_dict
            fixed = {}
            for k, v in state_dict.items():
                fixed.setdefault(k.replace('.wrapped.', '.'), v)  # канонический ключ выигрывает
            state_dict = fixed

            from transformers import CLIPTextConfig, CLIPTextModel
            config = CLIPTextConfig.from_pretrained(config_path)

            to_args = dict(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype())

            with modeling_utils.no_init_weights():
                with using_forge_operations(**to_args, manual_cast_enabled=True):
                    model = IntegratedCLIP(CLIPTextModel, config, add_text_projection=True).to(**to_args)

            state_dict = dequantize_bnb_state_dict(state_dict)
            load_state_dict(model, state_dict, ignore_errors=[
                'transformer.text_projection.weight',
                'transformer.text_model.embeddings.position_ids',
                'logit_scale'
            ], log_name=cls_name)

            return model
        if cls_name == 'T5EncoderModel':
            # Try loading from models/CLIP/ if state_dict is empty (UNet-only models)
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                clip_dir = os.path.join(os.path.dirname(dir_path), 'models', 'CLIP')
                if os.path.isdir(clip_dir):
                    import safetensors.torch as st
                    for fname in os.listdir(clip_dir):
                        if 't5' in fname.lower() and fname.lower().endswith('.safetensors'):
                            fpath = os.path.join(clip_dir, fname)
                            try:
                                loaded = st.load_file(fpath)
                                if len(loaded) > 16:
                                    print(f'Loading T5 from: {fpath} ({len(loaded)} keys)')
                                    state_dict = loaded
                                    break
                            except Exception as e:
                                print(f'Failed to load {fname}: {e}')
            
            # Auto-download T5 if still missing ( gated by FORGE_ALLOW_DOWNLOAD )
            ALLOW_DOWNLOAD = os.environ.get('FORGE_ALLOW_DOWNLOAD', '0') != '0'
            if not isinstance(state_dict, dict) or len(state_dict) <= 16:
                if not ALLOW_DOWNLOAD:
                    print('[loader] T5-XXL not found. Set FORGE_ALLOW_DOWNLOAD=1 to enable auto-download.')
                    assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have T5 state dict!'
                else:
                    from backend.auto_download import auto_download_missing_components
                    print()
                    print('[AUTO] T5-XXL not found. Attempting auto-download...')
                    success, msg = auto_download_missing_components(
                        state_dict_keys=[],
                        additional_modules=[],
                        interactive=False
                    )
                    if success:
                        print('[OK] T5 downloaded. Retrying load...')
                        import safetensors.torch as st
                        for fname in os.listdir(clip_dir):
                            if 't5' in fname.lower() and fname.lower().endswith('.safetensors'):
                                fpath = os.path.join(clip_dir, fname)
                                try:
                                    loaded = st.load_file(fpath)
                                    if len(loaded) > 16:
                                        print(f'Loading T5 from: {fpath} ({len(loaded)} keys)')
                                        state_dict = loaded
                                        break
                                except:
                                    pass
            
            assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have T5 state dict!'

            # Fix key prefixes: T5 safetensors use 'encoder.*' but model expects 'transformer.encoder.*'
            fixed_state_dict = {}
            for k, v in state_dict.items():
                if k == 'shared.weight':
                    fixed_state_dict['transformer.shared.weight'] = v
                elif k.startswith('encoder.') and not k.startswith('encoder.embed_tokens'):
                    fixed_state_dict['transformer.' + k] = v
                elif k.startswith('encoder.embed_tokens.weight'):
                    fixed_state_dict['transformer.encoder.embed_tokens.weight'] = v
                else:
                    fixed_state_dict[k] = v
            state_dict = fixed_state_dict

            from backend.nn.t5 import IntegratedT5
            config = read_arbitrary_config(config_path)

            storage_dtype = memory_management.text_encoder_dtype()
            state_dict_dtype = memory_management.state_dict_dtype(state_dict)

            PREQUANT_TE = (torch.float8_e4m3fn, torch.float8_e5m2, 'nf4', 'fp4', 'gguf')
            if state_dict_dtype in PREQUANT_TE:
                storage_dtype = state_dict_dtype
                print(f'Using Detected T5 Data Type: {state_dict_dtype}')
                if state_dict_dtype in ('nf4', 'fp4', 'gguf'):
                    print(f'Using pre-quant state dict!')
                if state_dict_dtype == 'gguf':
                    beautiful_print_gguf_state_dict_statics(state_dict)
            else:
                print(f'Using Default T5 Data Type: {storage_dtype}')

            if storage_dtype in ['nf4', 'fp4', 'gguf']:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=memory_management.text_encoder_dtype(), manual_cast_enabled=False, bnb_dtype=storage_dtype):
                        model = IntegratedT5(config)
            else:
                with modeling_utils.no_init_weights():
                    with using_forge_operations(device=memory_management.cpu, dtype=storage_dtype, manual_cast_enabled=True):
                        model = IntegratedT5(config)

            state_dict = dequantize_bnb_state_dict(state_dict)
            load_state_dict(model, state_dict, log_name=cls_name, ignore_errors=['transformer.encoder.embed_tokens.weight', 'logit_scale'])

            return model
        if cls_name in ['UNet2DConditionModel', 'FluxTransformer2DModel', 'SD3Transformer2DModel', 'ChromaTransformer2DModel']:
            assert isinstance(state_dict, dict) and len(state_dict) > 16, 'You do not have model state dict!'

            model_loader = None
            if cls_name == 'UNet2DConditionModel':
                model_loader = lambda c: IntegratedUNet2DConditionModel.from_config(c)
            elif cls_name == 'FluxTransformer2DModel':
                from backend.nn.flux import IntegratedFluxTransformer2DModel
                model_loader = lambda c: IntegratedFluxTransformer2DModel(**c)
            elif cls_name == 'ChromaTransformer2DModel':
                from backend.nn.chroma import IntegratedChromaTransformer2DModel
                model_loader = lambda c: IntegratedChromaTransformer2DModel(**c)
            elif cls_name == 'SD3Transformer2DModel':
                from backend.nn.mmditx import MMDiTX
                model_loader = lambda c: MMDiTX(**c)

            unet_config = guess.unet_config.copy()
            state_dict_parameters = memory_management.state_dict_parameters(state_dict)
            state_dict_dtype = memory_management.state_dict_dtype(state_dict)
            overwrite = backend.args.dynamic_args.get('forge_unet_storage_dtype')
            load_device = memory_management.get_torch_device()

            PREQUANT = (torch.float8_e4m3fn, torch.float8_e5m2, 'nf4', 'fp4', 'gguf')
            BNB_QUANTS = ('nf4', 'fp4')
            fp8_bridge = False

            # Приоритет: предквантованный чекпоинт > флаг > auto-detect
            if state_dict_dtype in PREQUANT:
                storage_dtype = state_dict_dtype
                print(f'Using Detected UNet Type: {state_dict_dtype}')
                if overwrite is not None and overwrite != state_dict_dtype:
                    print(f'[loader] ignore storage-dtype={overwrite}: checkpoint is pre-quantized')
                if state_dict_dtype in ('nf4', 'fp4', 'gguf'):
                    print(f'Using pre-quant state dict!')
                if state_dict_dtype == 'gguf':
                    beautiful_print_gguf_state_dict_statics(state_dict)
                # Мост: если bnb не работает на этом GPU — деквантуем и квантуем в FP8
                if state_dict_dtype in BNB_QUANTS and not bnb_available(load_device, state_dict_dtype):
                    ok = bnb_available(load_device, state_dict_dtype)
                    reason = bnb_reason(load_device, state_dict_dtype)
                    print(f'[loader] bnb/{state_dict_dtype} probe: {"OK" if ok else "FAIL"}'
                          + ('' if ok else f' ({reason})'))
                    dequantize_bnb(state_dict)
                    storage_dtype = torch.float8_e4m3fn
                    fp8_bridge = True
                    print('[loader] fallback: NF4/FP4 -> FP8 (weights stay resident on 16 GB)')
            elif overwrite is not None:
                storage_dtype = overwrite
            else:
                storage_dtype = memory_management.unet_dtype(
                    model_params=state_dict_parameters,
                    supported_dtypes=guess.supported_inference_dtypes,
                )
                model_path = os.environ.get('FORGE_CURRENT_MODEL_PATH')
                if model_path:
                    config_dtype = get_dtype_for_model(model_path)
                    if config_dtype != storage_dtype:
                        print(f'Using model dtype config: {config_dtype}')
                        storage_dtype = config_dtype

            load_device = memory_management.get_torch_device()
            computation_dtype = memory_management.get_computation_dtype(load_device, parameters=state_dict_parameters, supported_dtypes=guess.supported_inference_dtypes)
            offload_device = memory_management.unet_offload_device()

            if storage_dtype in ['nf4', 'fp4', 'gguf']:
                initial_device = memory_management.unet_inital_load_device(parameters=state_dict_parameters, dtype=computation_dtype)
                with using_forge_operations(device=initial_device, dtype=computation_dtype, manual_cast_enabled=False, bnb_dtype=storage_dtype):
                    model = model_loader(unet_config)
            else:
                initial_device = memory_management.unet_inital_load_device(parameters=state_dict_parameters, dtype=storage_dtype)
                need_manual_cast = storage_dtype != computation_dtype
                to_args = dict(device=initial_device, dtype=storage_dtype)

                with using_forge_operations(**to_args, manual_cast_enabled=need_manual_cast):
                    model = model_loader(unet_config).to(**to_args)

            # Мутаторы: мутируют state_dict на месте, возвращают его же
            # (безопасно присваивать, но не обязательно)
            state_dict = dequantize_bnb(state_dict)
            state_dict = restore_shapes(state_dict, model)
            state_dict = normalize_keys(state_dict, model)

            assert isinstance(state_dict, dict), f'state_dict corrupted: {type(state_dict).__name__}'
            load_state_dict(model, state_dict)

            # Мост NF4/FP4 -> FP8: рековантуем деквантованные веса
            if fp8_bridge:
                scales = requantize_to_fp8(state_dict, model)
                if scales:
                    applied = apply_weight_scales(model, scales)
                    print(f'[loader] FP8 bridge: {applied} scaled layers')

            if hasattr(model, '_internal_dict'):
                model._internal_dict = unet_config
            else:
                model.config = unet_config

            model.storage_dtype = storage_dtype
            model.computation_dtype = computation_dtype
            model.load_device = load_device
            model.initial_device = initial_device
            model.offload_device = offload_device

            return model

    print(f'Skipped: {component_name} = {lib_name}.{cls_name}')
    return None


def dequantize_bnb_state_dict(state_dict, model=None):
    """Dequantize bitsandbytes quantized tensors (NF4/FP4) back to regular PyTorch tensors.

    BNB saves quantized weights with _quantized=True attribute. When loading into a model
    that was NOT created with bnb_dtype, load_state_dict fails because quantized tensors
    cannot be assigned to nn.Linear parameters. This function detects and dequantizes them.

    Some checkpoints store weights in flattened shape [N, 1] instead of [M, N].
    """
    if not isinstance(state_dict, dict):
        return state_dict

    dequantized = False
    for k in list(state_dict.keys()):
        v = state_dict[k]
        if isinstance(v, torch.Tensor) and hasattr(v, '_quantized') and v._quantized:
            try:
                v = v.dequantize_as_pytorch_parameter()
                state_dict[k] = v
                # Remove BNB metadata keys — they're no longer needed
                for meta_key in [k + '.quant_state', k + '.quant_state_dict',
                                 k + '.bias_quant', k + '.weight_quant']:
                    if meta_key in state_dict:
                        del state_dict[meta_key]
                dequantized = True
            except Exception:
                pass

    # Fix flattened shapes: some NF4 checkpoints store weights as [N, 1] instead of [M, N]
    # This must run regardless of dequantized flag — tensors may already be dequantized
    for k in list(state_dict.keys()):
        v = state_dict[k]
        if isinstance(v, torch.Tensor) and v.dim() == 2 and v.shape[1] == 1:
            N = v.shape[0]
            # Try common hidden sizes for transformer models
            for d in [3072, 4096, 2048, 1024, 768, 512, 16384, 24576, 30720]:
                if N % d == 0:
                    M = N // d
                    try:
                        state_dict[k] = v.reshape(M, d)
                        dequantized = True
                    except RuntimeError:
                        pass
                    break

    if dequantized:
        print('[loader] Fixed NF4 flattened tensors from state dict')

    return state_dict


def _pick_vae(vae_dir: str, latent_channels: int) -> str | None:
    """Выбор VAE по числу латентных каналов. Читает только метаданные safetensors.

    get_slice(...).get_shape() не читает данные вообще.
    Для Flux нужен 16-канальный VAE, а не SD15-шный 4-канальный.
    """
    from safetensors import safe_open

    for fname in sorted(os.listdir(vae_dir)):
        if not fname.lower().endswith('.safetensors'):
            continue
        path = os.path.join(vae_dir, fname)
        try:
            with safe_open(path, framework='pt') as f:
                keys = f.keys()
                if len(keys) <= 16:
                    continue
                for key in ('decoder.conv_in.weight',
                            'first_stage_model.decoder.conv_in.weight'):
                    if key in keys:
                        if int(f.get_slice(key).get_shape()[1]) == latent_channels:
                            return path
                        break
        except Exception as exc:
            print(f'[loader] skip VAE {fname}: {exc}')
    return None


def replace_state_dict(sd, asd, guess):
    vae_key_prefix = guess.vae_key_prefix[0]
    text_encoder_key_prefix = guess.text_encoder_key_prefix[0]

    if 'enc.blk.0.attn_k.weight' in asd:
        wierd_t5_format_from_city96 = {
            "enc.": "encoder.",
            ".blk.": ".block.",
            "token_embd": "shared",
            "output_norm": "final_layer_norm",
            "attn_q": "layer.0.SelfAttention.q",
            "attn_k": "layer.0.SelfAttention.k",
            "attn_v": "layer.0.SelfAttention.v",
            "attn_o": "layer.0.SelfAttention.o",
            "attn_norm": "layer.0.layer_norm",
            "attn_rel_b": "layer.0.SelfAttention.relative_attention_bias",
            "ffn_up": "layer.1.DenseReluDense.wi_1",
            "ffn_down": "layer.1.DenseReluDense.wo",
            "ffn_gate": "layer.1.DenseReluDense.wi_0",
            "ffn_norm": "layer.1.layer_norm",
        }
        wierd_t5_pre_quant_keys_from_city96 = ['shared.weight']
        asd_new = {}
        for k, v in asd.items():
            for s, d in wierd_t5_format_from_city96.items():
                k = k.replace(s, d)
            asd_new[k] = v
        for k in wierd_t5_pre_quant_keys_from_city96:
            asd_new[k] = asd_new[k].dequantize_as_pytorch_parameter()
        asd.clear()
        asd = asd_new

    if "decoder.conv_in.weight" in asd:
        keys_to_delete = [k for k in sd if k.startswith(vae_key_prefix)]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[vae_key_prefix + k] = v


    ##  identify model type
    flux_test_key = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
    sd3_test_key = "model.diffusion_model.final_layer.adaLN_modulation.1.bias"
    legacy_test_key = "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"

    model_type = "-"
    if legacy_test_key in sd:
        match sd[legacy_test_key].shape[1]:
            case 768:
                model_type = "sd1"
            case 1024:
                model_type = "sd2"
            case 1280:
                model_type = "xlrf"     # sdxl refiner model
            case 2048:
                model_type = "sdxl"
    elif flux_test_key in sd:
        model_type = "flux"
    elif sd3_test_key in sd:
        model_type = "sd3"

    ##  prefixes used by various model types for CLIP-L
    prefix_L = {
        "-"   : None,
        "sd1" : "cond_stage_model.transformer.",
        "sd2" : None,
        "xlrf": None,
        "sdxl": "conditioner.embedders.0.transformer.",
        "flux": "text_encoders.clip_l.transformer.",
        "sd3" : "text_encoders.clip_l.transformer.",
    }
    ##  prefixes used by various model types for CLIP-G
    prefix_G = {
        "-"   : None,
        "sd1" : None,
        "sd2" : None,
        "xlrf": "conditioner.embedders.0.model.transformer.",
        "sdxl": "conditioner.embedders.1.model.transformer.",
        "flux": None,
        "sd3" : "text_encoders.clip_g.transformer.",
    }
    ##  prefixes used by various model types for CLIP-H
    prefix_H = {
        "-"   : None,
        "sd1" : None,
        "sd2" : "conditioner.embedders.0.model.",
        "xlrf": None,
        "sdxl": None,
        "flux": None,
        "sd3" : None,
    }


    ##  VAE format 0 (extracted from model, could be sd1, sd2, sdxl, sd3).
    if "first_stage_model.decoder.conv_in.weight" in asd:
        channels = asd["first_stage_model.decoder.conv_in.weight"].shape[1]
        if model_type == "sd1" or model_type == "sd2" or model_type == "xlrf" or model_type == "sdxl":
            if channels == 4:
                for k, v in asd.items():
                    sd[k] = v
        elif model_type == "sd3":
            if channels == 16:
                for k, v in asd.items():
                    sd[k] = v

    ##  CLIP-H
    CLIP_H = {     #   key to identify source model             old_prefix
        'cond_stage_model.model.ln_final.weight'            : 'cond_stage_model.model.',
#        'text_model.encoder.layers.0.layer_norm1.bias'      : 'text_model'.    # would need converting
        }
    for CLIP_key in CLIP_H.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1024:
            new_prefix = prefix_H[model_type]
            old_prefix = CLIP_H[CLIP_key]

            if new_prefix is not None:
                for k, v in asd.items():
                    new_k = k.replace(old_prefix, new_prefix)
                    sd[new_k] = v

    ##  CLIP-G
    CLIP_G = {     #   key to identify source model                                                old_prefix
        'conditioner.embedders.1.model.transformer.resblocks.0.ln_1.bias'               : 'conditioner.embedders.1.model.transformer.',
        'text_encoders.clip_g.transformer.text_model.encoder.layers.0.layer_norm1.bias' : 'text_encoders.clip_g.transformer.',
        'text_model.encoder.layers.0.layer_norm1.bias'                                  : '',
        'transformer.resblocks.0.ln_1.bias'                                             : 'transformer.'
    }
    for CLIP_key in CLIP_G.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 1280:
            new_prefix = prefix_G[model_type]
            old_prefix = CLIP_G[CLIP_key]

            if new_prefix is not None:
                if "resblocks" not in CLIP_key and model_type != "sd3": # need to convert
                    def convert_transformers(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "{}text_model.embeddings.position_embedding.weight" : "{}positional_embedding",
                            "{}text_model.embeddings.token_embedding.weight"    : "{}token_embedding.weight",
                            "{}text_model.final_layer_norm.weight"              : "{}ln_final.weight",
                            "{}text_model.final_layer_norm.bias"                : "{}ln_final.bias",
                            "text_projection.weight"                            : "{}text_projection",
                        }
                        resblock_to_replace = {
                            "layer_norm1"           : "ln_1",
                            "layer_norm2"           : "ln_2",
                            "mlp.fc1"               : "mlp.c_fc",
                            "mlp.fc2"               : "mlp.c_proj",
                            "self_attn.out_proj"    : "attn.out_proj" ,
                        }

                        for x in keys_to_replace:   #   remove trailing 'transformer.' from new prefix
                            k = x.format(prefix_from)
                            statedict[keys_to_replace[x].format(prefix_to[:-12])] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}resblocks.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.q_proj", y)
                                weightsQ = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.k_proj", y)
                                weightsK = statedict.pop(k_from)
                                k_from = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_from, resblock, "self_attn.v_proj", y)
                                weightsV = statedict.pop(k_from)

                                k_to = "{}resblocks.{}.attn.in_proj_{}".format(prefix_to, resblock, y)

                                statedict[k_to] = torch.cat((weightsQ, weightsK, weightsV))
                        return statedict

                    asd = convert_transformers(asd, old_prefix, new_prefix, 32)
                    for k, v in asd.items():
                        sd[k] = v

                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v

    ##  CLIP-L
    CLIP_L = {     #   key to identify source model                                                    old_prefix
        'cond_stage_model.transformer.text_model.encoder.layers.0.layer_norm1.bias'         : 'cond_stage_model.transformer.',
        'conditioner.embedders.0.transformer.text_model.encoder.layers.0.layer_norm1.bias'  : 'conditioner.embedders.0.transformer.',
        'text_encoders.clip_l.transformer.text_model.encoder.layers.0.layer_norm1.bias'     : 'text_encoders.clip_l.transformer.',
        'text_model.encoder.layers.0.layer_norm1.bias'                                      : '',
        'transformer.resblocks.0.ln_1.bias'                                                 : 'transformer.'
    }

    for CLIP_key in CLIP_L.keys():
        if CLIP_key in asd and asd[CLIP_key].shape[0] == 768:
            new_prefix = prefix_L[model_type]
            old_prefix = CLIP_L[CLIP_key]

            if new_prefix is not None:
                if "resblocks" in CLIP_key: # need to convert
                    def transformers_convert(statedict, prefix_from, prefix_to, number):
                        keys_to_replace = {
                            "positional_embedding"  : "{}text_model.embeddings.position_embedding.weight",
                            "token_embedding.weight": "{}text_model.embeddings.token_embedding.weight",
                            "ln_final.weight"       : "{}text_model.final_layer_norm.weight",
                            "ln_final.bias"         : "{}text_model.final_layer_norm.bias",
                            "text_projection"       : "text_projection.weight",
                        }
                        resblock_to_replace = {
                            "ln_1"          : "layer_norm1",
                            "ln_2"          : "layer_norm2",
                            "mlp.c_fc"      : "mlp.fc1",
                            "mlp.c_proj"    : "mlp.fc2",
                            "attn.out_proj" : "self_attn.out_proj",
                        }

                        for k in keys_to_replace:
                            statedict[keys_to_replace[k].format(prefix_to)] = statedict.pop(k)

                        for resblock in range(number):
                            for y in ["weight", "bias"]:
                                for x in resblock_to_replace:
                                    k = "{}resblocks.{}.{}.{}".format(prefix_from, resblock, x, y)
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, resblock_to_replace[x], y)
                                    statedict[k_to] = statedict.pop(k)

                                k_from = "{}resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, y)
                                weights = statedict.pop(k_from)
                                shape_from = weights.shape[0] // 3
                                for x in range(3):
                                    p = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]
                                    k_to = "{}text_model.encoder.layers.{}.{}.{}".format(prefix_to, resblock, p[x], y)
                                    statedict[k_to] = weights[shape_from*x:shape_from*(x + 1)]
                        return statedict

                    asd = transformers_convert(asd, old_prefix, new_prefix, 12)
                    for k, v in asd.items():
                        sd[k] = v
                
                elif old_prefix == "":
                    for k, v in asd.items():
                        new_k = new_prefix + k
                        sd[new_k] = v
                else:
                    for k, v in asd.items():
                        new_k = k.replace(old_prefix, new_prefix)
                        sd[new_k] = v


    if 'encoder.block.0.layer.0.SelfAttention.k.weight' in asd:
        keys_to_delete = [k for k in sd if k.startswith(f"{text_encoder_key_prefix}t5xxl.")]
        for k in keys_to_delete:
            del sd[k]
        for k, v in asd.items():
            sd[f"{text_encoder_key_prefix}t5xxl.transformer.{k}"] = v

    return sd


def preprocess_state_dict(sd):
    if not any(k.startswith("model.diffusion_model") for k in sd.keys()):
        sd = {f"model.diffusion_model.{k}": v for k, v in sd.items()}

    return sd


def split_state_dict(sd, additional_state_dicts: list = None):
    sd = load_torch_file(sd)
    sd = preprocess_state_dict(sd)
    guess = huggingface_guess.guess(sd)

    if guess is None:
        from huggingface_guess.model_list import BASE
        unet_key_prefix = huggingface_guess.detection.unet_prefix_from_state_dict(sd)
        guess = BASE({})
        guess.unet_key_prefix = [unet_key_prefix]
        print(f'Warning: Model type not recognized, using BASE config. Prefix: {unet_key_prefix}')

    if isinstance(additional_state_dicts, list):
        for asd in additional_state_dicts:
            asd = load_torch_file(asd)
            sd = replace_state_dict(sd, asd, guess)
            del asd

    guess.clip_target = guess.clip_target(sd)
    guess.model_type = guess.model_type(sd)
    guess.ztsnr = 'ztsnr' in sd

    sd = guess.process_vae_state_dict(sd)

    state_dict = {
        guess.unet_target: try_filter_state_dict(sd, guess.unet_key_prefix),
        guess.vae_target: try_filter_state_dict(sd, guess.vae_key_prefix)
    }

    sd = guess.process_clip_state_dict(sd)

    for k, v in guess.clip_target.items():
        state_dict[v] = try_filter_state_dict(sd, [k + '.'])

    state_dict['ignore'] = sd

    print_dict = {k: len(v) for k, v in state_dict.items()}
    print(f'StateDict Keys: {print_dict}')

    del state_dict['ignore']

    return state_dict, guess

# To be removed once PR merged on huggingface_guess
chroma_is_in_huggingface_guess = hasattr(huggingface_guess.model_list, "Chroma")

if not chroma_is_in_huggingface_guess:
    class GuessChroma:
        huggingface_repo = 'Chroma'
        unet_extra_config = {
            'guidance_out_dim': 3072,
            'guidance_hidden_dim': 5120,
            'guidance_n_layers': 5
        }
        unet_remove_config = ['guidance_embed']
@torch.inference_mode()
def forge_loader(sd, additional_state_dicts=None):
    try:
        state_dicts, estimated_config = split_state_dict(sd, additional_state_dicts=additional_state_dicts)
    except Exception as e:
        # Print first 20 keys for debugging
        if isinstance(sd, dict):
            sample_keys = list(sd.keys())[:20]
            print(f"Debug - First 20 state_dict keys:")
            for k in sample_keys:
                print(f"  {k}")
        raise ValueError(f'Failed to recognize model type! Error: {str(e)}') from e
    
    if not chroma_is_in_huggingface_guess \
        and estimated_config.huggingface_repo == "black-forest-labs/FLUX.1-schnell"  \
        and "transformer" in state_dicts \
        and "distilled_guidance_layer.layers.0.in_layer.bias" in state_dicts["transformer"]:
        estimated_config.huggingface_repo = GuessChroma.huggingface_repo
        for x in GuessChroma.unet_extra_config:
            estimated_config.unet_config[x] = GuessChroma.unet_extra_config[x]
        for x in GuessChroma.unet_remove_config:
            del estimated_config.unet_config[x]
        state_dicts['text_encoder'] = state_dicts['text_encoder_2']
        del state_dicts['text_encoder_2'] 
    repo_name = estimated_config.huggingface_repo

    # Fallback for unrecognized models (huggingface_repo may be None)
    if repo_name is None:
        print(f'Warning: Model type not recognized, using fallback config')
        local_path = os.path.join(dir_path, 'huggingface', 'flux1-dev')
    else:
        local_path = os.path.join(dir_path, 'huggingface', repo_name)
    
    # Check if local_path exists and contains model_index.json, otherwise use a minimal config
    model_index_path = os.path.join(local_path, 'model_index.json')
    if os.path.isfile(model_index_path):
        config: dict = DiffusionPipeline.load_config(local_path)
    else:
        print(f'[GGUF/Unknown] Local config not found at {local_path}, using minimal diffusers config')
        config = {
            '_class_name': 'DiffusionPipeline',
            '_diffusers_version': '0.20.0.dev0',
            'unet': ['diffusers', 'UNet2DConditionModel'],
            'scheduler': ['diffusers', 'EulerDiscreteScheduler'],
            'vae': ['diffusers', 'AutoencoderKL'],
            'text_encoder': ['transformers', 'CLIPTextModel'],
            'tokenizer': ['transformers', 'CLIPTokenizer'],
        }
    huggingface_components = {}
    for component_name, v in config.items():
        if isinstance(v, list) and len(v) == 2:
            lib_name, cls_name = v
            component_sd = state_dicts.get(component_name, None)
            component = load_huggingface_component(estimated_config, component_name, lib_name, cls_name, local_path, component_sd)
            if component_sd is not None:
                del state_dicts[component_name]
            if component is not None:
                huggingface_components[component_name] = component

    yaml_config = None
    yaml_config_prediction_type = None

    try:
        import yaml
        from pathlib import Path
        config_filename = os.path.splitext(sd)[0] + '.yaml'
        if Path(config_filename).is_file():
            with open(config_filename, 'r') as stream:
                yaml_config = yaml.safe_load(stream)
    except ImportError:
        pass

    # Fix Huggingface prediction type using .yaml config or estimated config detection
    prediction_types = {
        'EPS': 'epsilon',
        'V_PREDICTION': 'v_prediction',
        'EDM': 'edm',
    }

    has_prediction_type = 'scheduler' in huggingface_components and hasattr(huggingface_components['scheduler'], 'config') and 'prediction_type' in huggingface_components['scheduler'].config

    if yaml_config is not None:
        yaml_config_prediction_type: str = (
                yaml_config.get('model', {}).get('params', {}).get('parameterization', '')
            or  yaml_config.get('model', {}).get('params', {}).get('denoiser_config', {}).get('params', {}).get('scaling_config', {}).get('target', '')
        )
        if yaml_config_prediction_type == 'v' or yaml_config_prediction_type.endswith(".VScaling"):
            yaml_config_prediction_type = 'v_prediction'
        else:
            # Use estimated prediction config if no suitable prediction type found
            yaml_config_prediction_type = ''

    if has_prediction_type:
        if yaml_config_prediction_type:
            huggingface_components['scheduler'].config.prediction_type = yaml_config_prediction_type
        else:
            huggingface_components['scheduler'].config.prediction_type = prediction_types.get(estimated_config.model_type.name, huggingface_components['scheduler'].config.prediction_type)

    if not chroma_is_in_huggingface_guess and estimated_config.huggingface_repo == "Chroma":
        return Chroma(estimated_config=estimated_config, huggingface_components=huggingface_components)
    for M in possible_models:
        if any(isinstance(estimated_config, x) for x in M.matched_guesses):
            return M(estimated_config=estimated_config, huggingface_components=huggingface_components)

    print('Failed to recognize model type!')
    return None
