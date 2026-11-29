# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Builds a tiny random Base checkpoint in checkpoints/, gives the tiny speech tokenizer a random encoder, and records voice cloning outputs in outputs/reference-clone.json, with qwen-tts 0.1.1.
# Run after reference.py, with: uv run reference_clone.py
import json, math, os, torch
from transformers import MimiConfig
from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Encoder, Qwen3TTSTokenizerV2Model

here = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(1)


def randomize(module):
    with torch.no_grad():
        for name, param in module.named_parameters():
            param.copy_(torch.randn_like(param) * 0.3)
        for name, buffer in module.named_buffers():
            if name.endswith("embed_sum"):
                buffer.copy_(torch.randn_like(buffer))
            elif name.endswith("cluster_usage"):
                buffer.copy_(torch.rand_like(buffer) + 0.5)


# A waveform at 24 kHz, 0.3 s: a rising tone and a quiet high one, which a test can rebuild
t = torch.arange(7200, dtype=torch.float32) / 24000
waveform = 0.5 * torch.sin(2 * math.pi * (200 + 600 * t) * t) + 0.05 * torch.sin(2 * math.pi * 3100 * t)
mels = mel_spectrogram(waveform.unsqueeze(0), n_fft=1024, num_mels=128, sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000).transpose(1, 2)

talker_config = dict(
    vocab_size=1056, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    rope_theta=10000, rope_scaling={"interleaved": True, "mrope_section": [2, 1, 1], "rope_type": "default", "type": "default"},
    num_code_groups=4, text_hidden_size=24, text_vocab_size=1000, max_position_embeddings=512,
    codec_pad_id=1040, codec_bos_id=1041, codec_eos_token_id=1042, codec_think_id=1043, codec_nothink_id=1044, codec_think_bos_id=1045, codec_think_eos_id=1046,
    codec_language_id={"english": 1050, "portuguese": 1051}, spk_id={}, spk_is_dialect={},
    code_predictor_config=dict(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        rope_theta=10000, num_code_groups=4, layer_types=["full_attention", "full_attention"], max_position_embeddings=512,
    ),
)
speaker_encoder_config = dict(
    mel_dim=128, enc_dim=32, enc_channels=[8, 8, 8, 8, 24], enc_kernel_sizes=[5, 3, 3, 3, 1], enc_dilations=[1, 2, 3, 4, 1],
    enc_attention_channels=4, enc_res2net_scale=4, enc_se_channels=4, sample_rate=24000,
)
config = Qwen3TTSConfig(
    talker_config=talker_config, speaker_encoder_config=speaker_encoder_config, tokenizer_type="qwen3_tts_tokenizer_12hz", tts_model_size="tiny", tts_model_type="base",
    im_start_token_id=1, im_end_token_id=4, tts_pad_token_id=997, tts_bos_token_id=998, tts_eos_token_id=999,
)
config.architectures = ["Qwen3TTSForConditionalGeneration"]
model = Qwen3TTSForConditionalGeneration(config).eval()
randomize(model)
model.save_pretrained(os.path.join(here, "checkpoints", "tiny-random-Qwen3TTSForConditionalGeneration-base"))

tokenizer_path = os.path.join(here, "checkpoints", "tiny-random-Qwen3TTSTokenizerV2Model")
tokenizer = Qwen3TTSTokenizerV2Model.from_pretrained(tokenizer_path).eval()
# The encoder reference.py made cannot quantize, its projection being wider than its codebooks; this one downsamples 12 times, then 2 times more, to one frame for every 24 samples
encoder_config = MimiConfig(
    hidden_size=16, num_filters=4, num_residual_layers=1, upsampling_ratios=[3, 2, 2], codebook_size=32, codebook_dim=8, vector_quantization_hidden_dimension=8,
    num_quantizers=4, num_semantic_quantizers=1, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8, intermediate_size=32,
    sliding_window=4, upsample_groups=16, sampling_rate=24000, frame_rate=1000, use_causal_conv=True, pad_mode="constant",
)
tokenizer.config.encoder_config = encoder_config
tokenizer.config.encode_downsample_rate = 24
tokenizer.encoder = Qwen3TTSTokenizerV2Encoder._from_config(encoder_config).eval()
randomize(tokenizer.encoder)
tokenizer.save_pretrained(tokenizer_path)

# 221 samples: not a whole number of frames, and 19 positions for the encoder's transformer, past its sliding window of 4
n = torch.arange(221, dtype=torch.float32)
encoder_waveform = 0.5 * torch.sin(n * 0.37) + 0.1 * torch.sin(n * 2.9)

with torch.no_grad():
    speaker_embedding = model.speaker_encoder(mels)[0]
    encoder = tokenizer.encoder
    encoded = encoder.encode(input_values=encoder_waveform.view(1, 1, -1), return_dict=True)
    ref_codes = tokenizer.encode(encoder_waveform.view(1, -1), padding_mask=torch.ones(1, 221, dtype=torch.long)).audio_codes[0]
    hidden = encoder.encoder(encoder_waveform.view(1, 1, -1))
    transformer = encoder.encoder_transformer(hidden.transpose(1, 2)).last_hidden_state

    input_ids = torch.tensor([[1, 2, 3, 10, 11, 12, 13, 14, 4, 5, 1, 2, 3]])
    ref_ids = torch.tensor([[1, 2, 3, 30, 31, 32, 4, 5]])
    short_ref_codes = torch.randint(0, 32, (6, 4))
    long_ref_codes = torch.randint(0, 32, (12, 4))

    def clone(ref_code, x_vector_only):
        prefill = []
        hook = model.talker.codec_head.register_forward_hook(lambda _m, _i, out: prefill.append(out) if not prefill else None)
        prompt = {"ref_code": [ref_code], "ref_spk_embedding": [speaker_embedding], "x_vector_only_mode": [x_vector_only], "icl_mode": [not x_vector_only]}
        codes, _ = model.generate(
            input_ids=[input_ids], ref_ids=[None if x_vector_only else ref_ids], voice_clone_prompt=prompt, languages=["english"], non_streaming_mode=False,
            max_new_tokens=12, do_sample=False, subtalker_dosample=False, repetition_penalty=1.05,
        )
        hook.remove()
        return codes[0], prefill[0]

    x_vector_codes, x_vector_logits = clone(None, True)
    icl_short_codes, icl_short_logits = clone(short_ref_codes, False)
    icl_long_codes, icl_long_logits = clone(long_ref_codes, False)

reference = {
    "waveform": waveform.tolist(),
    "mels shape": list(mels.shape),
    "mels": mels[0, :3, :4].tolist(),
    "mels last frame": mels[0, -1, -4:].tolist(),
    "mels mean": mels.mean().item(),
    "speaker_embedding": speaker_embedding[:6].tolist(),
    "speaker_embedding sum": speaker_embedding.sum().item(),
    "encoder waveform": encoder_waveform.tolist(),
    "encoder hidden_state shape": list(transformer.shape),
    "encoder hidden_state": transformer[0, -3:, :3].tolist(),
    "encoder codes": encoded.audio_codes[0].T.tolist(),
    "ref codes": ref_codes.tolist(),
    "input_ids": input_ids.tolist(),
    "ref_ids": ref_ids.tolist(),
    "short ref codes": short_ref_codes.tolist(),
    "long ref codes": long_ref_codes.tolist(),
    "x-vector prompt length": x_vector_logits.shape[1],
    "x-vector prompt logits": x_vector_logits[0, -3:, :3].tolist(),
    "icl short prompt length": icl_short_logits.shape[1],
    "icl short prompt logits": icl_short_logits[0, -3:, :3].tolist(),
    "icl long prompt length": icl_long_logits.shape[1],
    "icl long prompt logits": icl_long_logits[0, -3:, :3].tolist(),
    "x-vector greedy codes": x_vector_codes.tolist(),
    "icl short greedy codes": icl_short_codes.tolist(),
    "icl long greedy codes": icl_long_codes.tolist(),
}
with open(os.path.join(here, "outputs", "reference-clone.json"), "w") as f:
    json.dump(reference, f, indent=2)
print(json.dumps({k: v for k, v in reference.items() if "waveform" not in k}))
