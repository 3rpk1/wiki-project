# Containers

1. Spark Master
2. Airflow






# Rough folder structure

wiki_project/
│
├── README.md
├── .gitignore
├── .dockerignore
├── docker-compose.yml
├── Makefile
│
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── cd.yml
│
├── airflow/
│   ├── dags/
│   │   └── wikipedia_pipeline.py
│   │
│   ├── logs/
│   └── plugins/
│
├── spark/
│   ├── jobs/
│   │   ├── extract_science_articles.py
│   │   ├── clean_articles.py
│   │   └── build_dataset.py
│   │
│   └── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── enwiki-latest-pages-articles-multistream.xml.bz2
│   │
│   ├── interim/
│   │   └── science_articles/
│   │
│   ├── processed/
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   │
│   └── embeddings/
│
├── src/
│   ├── models/
│   │   ├── tfidf_model.py
│   │   ├── minilm_model.py
│   │   └── fine_tune.py
│   │
│   ├── retrieval/
│   │   ├── build_index.py
│   │   └── search.py
│   │
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   └── evaluation/
│       └── evaluate_retrieval.py
│
├── mlflow/
│   └── artifacts/
│
├── dvc/
│   └── README.md
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_retrieval.py
│   └── test_api.py
│
├── docker/
│   ├── spark/
│   │   └── Dockerfile
│   │
│   ├── airflow/
│   │   ├── Dockerfile
│   │   └── requirements.txt
│   │
│   └── api/
│       └── Dockerfile
│
└── configs/
    ├── preprocessing.yaml
    └── model.yaml