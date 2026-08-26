
## SciencExplore - Semantic Search on Wikipedia Science Articles

The application takes a science query from the user and retrieves top 10 related wikipedia articles that will enlighten the user to explore more and go down the rabbit hole of science!

Side note: The project is similar to a problem definition in our domain (aerospace), where an intelligent system is required to read through a manufacturing discrepancy text on aircraft componenets and come up with similar problems/solutions in the past.


## Justification of tools

**Apache Spark:** We are processing a huge raw xml dump (26GB) of all the wikipedia articles and then filtering out just the science articles from them for the dataset preparation. The data preparation and processing involves steps like parsing the xml file and retrieving the title and summary from the xml tags. Only one container for Spark is created and the job is run with local[*] as we are working in rstrictive environment and did not want to waste cpu or memory on running one more container for Spark-worker, parallel processing capability of the spark is anyway utilized.

**Apache Airflow:** 

docker logs wiki-airflow 2>&1 | grep -A 5 -B 5 "password"
docker exec wiki-airflow cat /opt/airflow/standalone_admin_password.txt

Airflow data processing dag can be started with this command: 


**Git:**
git diff --cached --stat



# project idea:
We'll do k-means clustering on the embedding space of the summary of the science wikipedia articles which are now saved in the data/processed. And then when user enter a query we'll create embedding for that and do cosine similarity search only in that cluster thereby reducing search time. 

* k-means models is the one we are training. 

* We'll embeddings generate useing the all-mini-lm for the 60,000 wiki science articles inside data processed/wiki/title_summary is the parquet file.

* For the user query also, we'll generate embeddings in the same manner using all-mini-lm. *And to predict the cluster, we'll use our trained k-means model.predict(), we'll deploy this k-means model in flask or fastapi*
