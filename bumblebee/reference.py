# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Builds two tiny random checkpoints in checkpoints/ with qwen-tts 0.1.1, Qwen's reference code, and records their outputs in outputs/reference.json.
# Run with: uv run reference.py
import json, os, torch
from transformers import MimiConfig
from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Config
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Model

here = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(0)


def randomize(model):
    # Random initialization leaves several parameters constant (layer scales, Snake activations, ConvNeXt gammas), which would hide mistakes in them
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.randn_like(param) * 0.3)
            if name.endswith("cluster_usage"):
                param.abs_().add_(0.5)


# Audio codes 0..31; the codec vocabulary reaches past 1024 because generation suppresses its last 1024 ids, except the end of speech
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
config = Qwen3TTSConfig(
    talker_config=talker_config, tokenizer_type="qwen3_tts_tokenizer_12hz", tts_model_size="tiny", tts_model_type="voice_design",
    im_start_token_id=1, im_end_token_id=4, tts_pad_token_id=997, tts_bos_token_id=998, tts_eos_token_id=999,
)
config.architectures = ["Qwen3TTSForConditionalGeneration"]
model = Qwen3TTSForConditionalGeneration(config).eval()
randomize(model)
model.save_pretrained(os.path.join(here, "checkpoints", "tiny-random-Qwen3TTSForConditionalGeneration"))
talker = model.talker


def talker_embeddings(text_ids, codec_ids):
    embeddings = talker.text_projection(talker.model.text_embedding(text_ids))
    tables = [talker.model.codec_embedding] + list(talker.code_predictor.model.codec_embedding)
    for group, table in enumerate(tables):
        ids = codec_ids[..., group]
        present = (ids >= 0).unsqueeze(-1)
        embeddings = embeddings + table(ids.clamp(min=0)) * present
    return embeddings


# A prompt as voice design builds it: role, the codec's think and language prefix, the text with codec pads, then the first frame of all groups
text_ids = torch.tensor([[1, 2, 3, 997, 997, 997, 997, 998, 10, 11, 12, 999, 997, 997]])
none, pad = -1, 1040
codec_ids = torch.tensor([[
    [none] * 4, [none] * 4, [none] * 4,
    [1043, none, none, none], [1045, none, none, none], [1051, none, none, none], [1046, none, none, none], [pad, none, none, none],
    [pad, none, none, none], [pad, none, none, none], [pad, none, none, none], [pad, none, none, none], [1041, none, none, none],
    [5, 6, 7, 8],
]])
attention_mask = torch.ones_like(text_ids)

predictor_hidden = torch.sin(torch.arange(32, dtype=torch.float32)).unsqueeze(0)
predictor_codes = torch.tensor([[3, 17, 30]])

with torch.no_grad():
    talker_out = talker.model(inputs_embeds=talker_embeddings(text_ids, codec_ids), attention_mask=attention_mask)
    talker_hidden = talker_out.last_hidden_state
    talker_logits = talker.codec_head(talker_hidden)

    predictor = talker.code_predictor
    embeds = [predictor_hidden.unsqueeze(1), talker.model.codec_embedding(predictor_codes[:, :1])]
    embeds += [predictor.model.codec_embedding[i - 1](predictor_codes[:, i : i + 1]) for i in range(1, predictor_codes.shape[1])]
    predictor_hidden_states = predictor.model(inputs_embeds=predictor.small_to_mtp_projection(torch.cat(embeds, dim=1))).last_hidden_state
    predictor_logits = torch.stack([predictor.lm_head[i](predictor_hidden_states[:, i + 1]) for i in range(predictor_codes.shape[1])], dim=1)

    # Greedy voice design, as generate_voice_design calls it, from the token ids of a role, a text and an instruction
    input_ids = torch.tensor([[1, 2, 3, 10, 11, 12, 13, 14, 4, 5, 1, 2, 3]])
    instruct_ids = torch.tensor([[1, 6, 3, 20, 21, 22, 4, 3]])
    codes, _ = model.generate(
        input_ids=[input_ids], instruct_ids=[instruct_ids], languages=["portuguese"], non_streaming_mode=True,
        max_new_tokens=12, do_sample=False, subtalker_dosample=False, repetition_penalty=1.05,
    )

decoder_config = dict(
    codebook_size=32, codebook_dim=16, latent_dim=24, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=4, head_dim=8, sliding_window=4, num_quantizers=4,
    upsample_rates=[2, 3], upsampling_ratios=[2], decoder_dim=32, rms_norm_eps=1e-5, layer_scale_initial_scale=0.01,
)
encoder_config = dict(
    hidden_size=16, num_filters=4, num_residual_layers=1, upsampling_ratios=[3, 2, 2], codebook_size=32, codebook_dim=16,
    num_quantizers=4, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=8, intermediate_size=32, sliding_window=4, upsample_groups=16,
)
tokenizer_config = Qwen3TTSTokenizerV2Config(
    encoder_config=encoder_config, decoder_config=decoder_config, encoder_valid_num_quantizers=4,
    input_sample_rate=24000, output_sample_rate=24000, decode_upsample_rate=12, encode_downsample_rate=12,
)
tokenizer_config.architectures = ["Qwen3TTSTokenizerV2Model"]
tokenizer = Qwen3TTSTokenizerV2Model(tokenizer_config).eval()
randomize(tokenizer)

audio_codes = torch.randint(0, 32, (1, 10, 4))


def unclamped(codes):
    decoder = tokenizer.decoder
    hidden = decoder.quantizer.decode(codes.transpose(1, 2))
    hidden = decoder.pre_conv(hidden).transpose(1, 2)
    hidden = decoder.pre_transformer(inputs_embeds=hidden).last_hidden_state.permute(0, 2, 1)
    for blocks in decoder.upsample:
        for block in blocks:
            hidden = block(hidden)
    for block in decoder.decoder:
        hidden = block(hidden)
    return hidden.squeeze(1)


with torch.no_grad():
    # The waveform is clamped to [-1, 1]; scaling the last convolution, which is linear, brings its peak to 0.8 so every sample shows
    scale = 0.8 / unclamped(audio_codes).abs().max()
    tokenizer.decoder.decoder[-1].conv.weight.mul_(scale)
    tokenizer.decoder.decoder[-1].conv.bias.mul_(scale)
    waveform = tokenizer.decoder(audio_codes.transpose(1, 2)).squeeze(1)
    raw = unclamped(audio_codes)
tokenizer.save_pretrained(os.path.join(here, "checkpoints", "tiny-random-Qwen3TTSTokenizerV2Model"))

reference = {
    "talker text_ids": text_ids.tolist(),
    "talker codec_ids": codec_ids.tolist(),
    "talker logits": talker_logits[:, -3:, :3].tolist(),
    "talker logits last frame audio codes": talker_logits[:, -1, :32].tolist(),
    "talker hidden_state": talker_hidden[:, -3:, :3].tolist(),
    "predictor hidden_state input": predictor_hidden.tolist(),
    "predictor codec_ids": predictor_codes.tolist(),
    "predictor logits": predictor_logits[:, :, :4].tolist(),
    "voice design input_ids": input_ids.tolist(),
    "voice design instruct_ids": instruct_ids.tolist(),
    "voice design greedy codes": codes[0].tolist(),
    "audio_codes": audio_codes.tolist(),
    "waveform shape": list(waveform.shape),
    "waveform": waveform[:, :8].tolist(),
    "waveform every 10th sample": waveform[:, ::10].tolist(),
    "waveform largest magnitude": waveform.abs().max().item(),
    "waveform before clamp": raw[:, ::7][:, :12].tolist(),
}
with open(os.path.join(here, "outputs", "reference.json"), "w") as f:
    json.dump(reference, f, indent=2)
print(json.dumps({k: reference[k] for k in ["talker logits", "predictor logits", "voice design greedy codes", "waveform shape", "waveform"]}))
