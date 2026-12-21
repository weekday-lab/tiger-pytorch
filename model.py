import torch
from transformers import T5Config, T5ForConditionalGeneration

from .data import TokenCodec


def build_model(
    codec: TokenCodec,
    d_model: int = 384,
    d_ff: int = 1024,
    num_layers: int = 4,
    num_heads: int = 6,
    dropout: float = 0.1,
    d_kv: int = 0,
) -> T5ForConditionalGeneration:
    config = T5Config(
        vocab_size=codec.vocab_size,
        d_model=d_model,
        d_kv=d_kv or d_model // num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        num_decoder_layers=num_layers,
        num_heads=num_heads,
        dropout_rate=dropout,
        decoder_start_token_id=codec.bos_id,
        eos_token_id=codec.eos_id,
        pad_token_id=codec.pad_id,
        tie_word_embeddings=True,
        use_cache=False,
    )
    return T5ForConditionalGeneration(config)


@torch.no_grad()
def score_sids(
    model: T5ForConditionalGeneration,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    candidate_sids: torch.Tensor,
    codec: TokenCodec,
    batch_size: int = 256,
) -> torch.Tensor:
    """Teacher-forced log p(Semantic ID | history) for each candidate."""
    model.eval()
    encoder_outputs = model.encoder(input_ids=input_ids, attention_mask=attention_mask)
    enc = encoder_outputs.last_hidden_state
    scores = []
    num_candidates = candidate_sids.shape[0]
    for start in range(0, num_candidates, batch_size):
        sids = candidate_sids[start : start + batch_size]
        n = sids.shape[0]
        decoder_input_ids = torch.cat(
            [
                torch.full((n, 1), codec.bos_id, dtype=torch.long, device=sids.device),
                sids[:, :-1],
            ],
            dim=1,
        )
        decoder_attention_mask = torch.ones_like(decoder_input_ids)
        out = model.decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask,
            encoder_hidden_states=enc.expand(n, -1, -1),
            encoder_attention_mask=attention_mask.expand(n, -1),
        )
        logits = model.lm_head(out.last_hidden_state * (model.model_dim**-0.5))
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        token_lp = log_probs.gather(-1, sids.unsqueeze(-1)).squeeze(-1)
        scores.append(token_lp.sum(dim=-1))
    return torch.cat(scores, dim=0)


@torch.no_grad()
def generate_sids(
    model: T5ForConditionalGeneration,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    codec: TokenCodec,
    num_beams: int = 20,
    num_return_sequences: int = 20,
) -> torch.Tensor:
    model.eval()
    output = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=codec.num_levels,
        num_beams=num_beams,
        num_return_sequences=min(num_return_sequences, num_beams),
        decoder_start_token_id=codec.bos_id,
        eos_token_id=codec.eos_id,
        pad_token_id=codec.pad_id,
        do_sample=False,
    )
    return output
