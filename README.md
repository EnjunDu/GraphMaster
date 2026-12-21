# GraphMaster

GraphMaster uses retrieval-augmented LLM agents to synthesize nodes and edges for text-attributed graphs.

## Installation

Use Python 3.11 and install the runtime dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Graph synthesis

Download a graph JSON file from the [GraphMaster datasets](https://huggingface.co/datasets/EnjunDu/GraphMaster/tree/main) or supply your own. The input is a JSON array of nodes with `node_id`, `label`, `text`, `neighbors`, and `mask` fields. Each neighbor ID must refer to another node in the array. Use `Train` for training nodes.

```sh
mkdir -p data
curl -fL https://huggingface.co/datasets/EnjunDu/GraphMaster/resolve/main/SubCora.json -o data/SubCora.json
cd src
python main.py --data_file ../data/SubCora.json --llm_model QwQ --gpu 0
```

`--llm_model` also accepts a Hugging Face model ID or a local model path. Set `--gpu` to the CUDA device IDs for your model. Run `python main.py --help` for the other options.

The pipeline writes the enhanced graph alongside the input with the suffix `_enhanced.json` and writes runtime logs under `log/` in the working directory.

## GNN training

See the [GNN training instructions](Verification/README.md) for GCN, GAT, GraphSAGE, and JKNet.

## License

MIT License
