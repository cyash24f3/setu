# BoliDesk

Route English and Hinglish support messages to the right queue. The browser uses a TF-IDF classifier trained on 4,800 synthetic messages. The comparison view shows recorded Q4 and Q8 outputs for 50 held-out examples.

[Try BoliDesk](https://bolidesk.onrender.com/) · [Results](reports/RESULTS.md) · [Inference service](https://github.com/cyash24f3/vaahan)

Try `refund ka current status kya hai`. Compare the predicted category with the closest example, then inspect any rejected fields in **Compare Qwen runs**.

## Training setup

The MLX training path requires Apple silicon.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[mlx,tracking,demo,dev]'
```

Use `setu validate` to check the dataset after generation. See the [training commands](docs/training.md) and [experiment protocol](docs/EXPERIMENTS.md).

[Dataset](cards/DATASET_CARD.md) · [Architecture](docs/ARCHITECTURE.md) · [Annotation rules](docs/ANNOTATION_GUIDE.md)
