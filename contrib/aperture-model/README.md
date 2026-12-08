aperture-model
==============

Tooling for the model that ApertureCoin's rounds train
(`doc/pouw-v3.md`, `doc/protocol-model-v3.md`).

- `aperture_model/intops.py`: the integer decoder profile `aperture-int-v1`
  (normative).
- `aperture_model/qwen3.py`: the normative integer forward and backward pass,
  the .apm writer, and the deterministic tiny test model.
- `aperture_model/apm.py`: the .apm container, weights_root and model_id.
- `aperture_model/optim.py`: the fixed-point optimizer.
- `aperture_model/round.py`: the round: the corpus, the inputs' canonical
  encoding and the training loop.
- `aperture_model/powv3.py`: the epoch's spec, the batch and the panel.
- `convert.py`: maps a Hugging Face decoder checkpoint onto the profile and
  writes the .apm (a dense model; a mixture of experts is refused, because
  the profile is dense).
- `distill.py`: builds an epoch's assets - the corpus from a teacher's
  outputs on a prompt set, the student trained over it, and the chain
  parameters that pin both (`doc/distillation.md`, `doc/pouw-v3.md`). Its
  `plan` command is the autoresearch loop over the chain's own metric:
  candidate plans run as rounds, are scored on a held-out set, and are
  kept only by an exact paired sign test, with a receipt per verdict.
- `test/test_intprofile.py`: golden vectors that every implementation must
  reproduce.
- `test/test_round.py`, `test/test_roundrun.py`: the round's golden values.
- `test/test_distill.py`: the epoch builder over the tiny models.
- `test/test_convert.py`: the converter round-tripped through the tiny model.


The golden vectors:

```
pip install -r requirements.txt
python3 test/test_intprofile.py
python3 test/test_optimizer.py
python3 test/test_powv3.py
python3 test/test_round.py
python3 test/test_roundrun.py
```
