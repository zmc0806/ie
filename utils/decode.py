import json
import torch
import torch.nn.functional as F

def batched_sequence_log_likelihood(
    logits,
    vocab_tensor,
    lengths,
    letter2id,
    logit_lengths,
):
    device = logits.device
    B, T, V = logits.shape
    W, S = vocab_tensor.shape

    log_probs = torch.log_softmax(logits, dim=-1)
    scores = None

    # Implement this function!

    return scores


def build_vocab_tensor(scr2id, letter2id, device="cpu"):
    vocab = list(scr2id.keys())

    unk = letter2id["<unk>"]

    words = []
    seqs = []

    for w in vocab:
        if w != '<unk>':
            wrapped = f"|{w.lower()}|"
            idxs = [letter2id.get(c, unk) for c in wrapped]

            words.append(w.lower())
            seqs.append(torch.tensor(idxs))

    lengths = torch.tensor([len(s) for s in seqs])
    max_len = lengths.max()

    vocab_size = len(seqs)

    vocab_tensor = torch.full(
        (vocab_size, max_len),
        fill_value=-1,          # padding
        dtype=torch.long
    )

    for i, s in enumerate(seqs):
        vocab_tensor[i, :len(s)] = s

    return words, vocab_tensor.to(device), lengths.to(device)


def decode_batch(logits, logit_lengths, dataset):

    words, vocab_tensor, lengths = build_vocab_tensor(
        dataset.scr2id,
        dataset.letter2id,
        device=logits.device
    )

    scores = batched_sequence_log_likelihood(
        logits, # [b, t, v]: P(y | x_t)
        vocab_tensor, # [w, s]: each row contains the letter indices of the corresponding word, wrapped in '|'. eg. "|money|" → [23, 22, 16, 5, 13, 20, 23]
        lengths, # [w]: length of each word
        dataset.letter2id, # {'a':18, 'b':6, ..., '|':23}
        logit_lengths # [b]: don't try to decode past the number of frames in each utterance!
    )

    if scores is not None:
        best_vocab_idx = scores.argmax(dim=1)
        return best_vocab_idx
