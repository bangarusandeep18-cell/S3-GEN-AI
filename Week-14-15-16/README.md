# Weeks 14, 15 and 16 - RAG retrieval lab

This combined CO3 project is based on the supplied Python program. It runs all three experiments in sequence.

- Week 14: clean documents, attach metadata, chunk with 25% overlap, store documents and chunks in MongoDB.
- Week 15: index 20,000 synthetic vectors in Chroma and compare HNSW recall@10 against average query latency for five ef_search values.
- Week 16: embed sample text with all-MiniLM-L6-v2, measure Hit Rate@k and MRR@k for chunk sizes 20, 40 and 80 and k=1,3,5; choose the best setting based on measured results.

## Windows PowerShell setup

Open Docker Desktop and wait until the engine is running. Check it:

```powershell
docker version
```

Create a dedicated MongoDB container, bound only to localhost on host port 27018 (so it does not replace any existing MongoDB on 27017):

```powershell
docker run -d --name rag-lab-mongo -p 127.0.0.1:27018:27017 mongo:7
docker exec rag-lab-mongo mongosh --quiet --eval "db.adminCommand({ping:1})"
```

If you have already created this exact lab container previously, start it instead: `docker start rag-lab-mongo`. Do not reuse an unrelated container.

Extract the ZIP to C:\LLM_PRACTICALS and open the Week-14-15-16 folder in VS Code.

```powershell
cd C:\LLM_PRACTICALS\Week-14-15-16
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m unittest -v
.\venv\Scripts\python.exe rag_lab_14_15_16.py
```

The first run may download an embedding model if not already cached. The HNSW benchmark can take several minutes. Wait for all three output tables and the final Best line.

To save the real output for your practical record, run the script with PowerShell Tee-Object:

```powershell
.\venv\Scripts\python.exe rag_lab_14_15_16.py | Tee-Object -FilePath results.txt
```

## Output
- docs/ - eight sample files generated on first run if empty.
- MongoDB rag_lab_week_14_15_16 database - documents and chunks collections.
- chroma_store/ - persistent local vector index for text chunks.
- Terminal - chunk counts, exact search baseline, recall vs latency table, Hit Rate/MRR table and best configuration.
- results.txt - created if using Tee-Object above.

Every run resets the two dedicated MongoDB lab collections and recreates its Chroma collections. Only use the dedicated lab database and directory; do not put personal documents into them. Stop the lab container when finished with `docker stop rag-lab-mongo`; use `docker start rag-lab-mongo` for later runs.

## Validation
Five isolated ingestion tests and compilation checks can be run without MongoDB or external packages. Full integration needs MongoDB, Chroma and the embedding model; actual measurements depend on the environment and must be obtained by running the program.
