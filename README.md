# Customer Segmentation Kmeans

Customer segmentation using K-Means clustering on purchase data

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Results

- KMeans clustering on customer purchase data
- Elbow method + silhouette analysis for optimal k
- 4 distinct customer segments identified

## Project Structure

```
├── main.py
├── src/
│   ├── data_loader.py
│   ├── model.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## License

MIT
