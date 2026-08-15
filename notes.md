
## SciencExplore - Semantic Search on Wikipedia Science Articles

The application takes a science query from the user and retrieves top 10 related wikipedia articles that will enlighten the user to explore more and go down the rabbit hole of science!

Side note: The project is similar to a problem definition in our domain (aerospace), where an intelligent system is required to read through a manufacturing discrepancy text on aircraft componenets and come up with similar problems/solutions in the past.


## Justification of tools

**Apache Spark:** We are processing a huge raw xml dump (26GB) of all the wikipedia articles and then filtering out just the science articles from them for the dataset preparation. The data preparation and processing involves steps like parsing the xml file and retrieving the title and summary from the xml tags. Only one container for Spark is created and the job is run with local[*] as we are working in rstrictive environment and did not want to waste cpu or memory on running one more container for Spark-worker, parallel processing capability of the spark is anyway utilized.

**Apache Airflow:** 

docker logs wiki-airflow 2>&1 | grep -A 5 -B 5 "password"

Airflow data processing dag can be started with this command: 