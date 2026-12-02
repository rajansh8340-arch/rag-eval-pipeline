# Vector Databases: Principles and Practice

Vector databases are specialized database systems designed to store, index, and query high-dimensional vector embeddings efficiently. They have become essential infrastructure for modern AI applications including semantic search, recommendation systems, and retrieval-augmented generation (RAG) pipelines.

## What Are Vector Databases

A vector database is a data management system optimized for storing and retrieving vectors — ordered arrays of numbers that represent data in a high-dimensional space. Unlike traditional relational databases that match on exact values or keyword-based search engines that rely on inverted indices, vector databases perform similarity search by finding the closest vectors to a given query vector in the embedding space. Each vector typically has hundreds or thousands of dimensions (e.g., 384 for all-MiniLM-L6-v2, 1536 for OpenAI text-embedding-ada-002). The database stores these vectors alongside metadata and original content, enabling both similarity-based retrieval and filtered queries.

## Embedding Representations

Embeddings are dense numerical representations of data produced by machine learning models, typically neural networks. Text embeddings capture semantic meaning: sentences with similar meanings produce vectors that are close together in the embedding space, even if they use entirely different words. For example, "the cat sat on the mat" and "a feline rested on the rug" would have similar embeddings despite sharing no content words. Popular embedding models include Sentence-BERT (all-MiniLM-L6-v2 producing 384-dimensional vectors), OpenAI's text-embedding-ada-002 (1536 dimensions), and Cohere's embed-english-v3.0 (1024 dimensions). The choice of embedding model significantly impacts retrieval quality, and models should be selected based on the specific domain and task requirements.

## Similarity Metrics

Vector databases support multiple distance or similarity metrics to compare vectors. The three most commonly used metrics are cosine similarity, Euclidean distance, and dot product similarity.

Cosine similarity measures the cosine of the angle between two vectors, defined as cos(θ) = (A·B) / (||A|| × ||B||). It ranges from -1 (opposite directions) to 1 (same direction), with 0 indicating orthogonality. Cosine similarity is particularly useful when the magnitude of the vectors is not important, only their direction. It is the most popular metric for text similarity because embedding magnitudes can vary based on text length.

Euclidean distance (L2 distance) measures the straight-line distance between two points in the vector space: d(A,B) = √(Σ(a_i - b_i)²). Smaller distances indicate more similar vectors. It considers both direction and magnitude, making it appropriate when vector magnitudes carry meaningful information.

Dot product similarity computes the sum of element-wise products: A·B = Σ(a_i × b_i). Unlike cosine similarity, it is affected by vector magnitude, so vectors with larger norms will tend to have larger dot products. It is computationally efficient and often used when vectors are already normalized.

## Indexing Algorithms

Exact nearest neighbor search requires comparing the query vector against every vector in the database, which becomes prohibitively expensive at scale. Approximate Nearest Neighbor (ANN) algorithms trade a small amount of accuracy for dramatically faster search times.

HNSW (Hierarchical Navigable Small World) is currently the most popular ANN algorithm. It constructs a multi-layer graph where each node represents a vector and edges connect nearby vectors. The top layers contain fewer, more widely-spaced nodes for coarse navigation, while lower layers are denser for fine-grained search. During query time, the algorithm starts at the top layer and greedily navigates to the closest node at each layer before descending. HNSW provides excellent recall (typically >95%) with sub-millisecond query times, even for millions of vectors. Key parameters include M (number of connections per node) and ef_construction (search width during index building).

IVF (Inverted File Index) partitions the vector space into clusters using k-means clustering. Each vector is assigned to its nearest cluster centroid. During search, only a subset of clusters (nprobe nearest to the query) are examined, dramatically reducing the search space. IVF provides a good balance between build time, search speed, and recall. The number of clusters (nlist) and probed clusters (nprobe) control the speed-accuracy tradeoff. IVF is often combined with Product Quantization (IVF-PQ) to reduce memory usage.

LSH (Locality-Sensitive Hashing) uses hash functions designed so that similar vectors are more likely to hash to the same bucket. Multiple hash tables with different hash functions increase recall. While historically popular, LSH has been largely superseded by HNSW and IVF in modern systems due to their superior recall-speed tradeoffs.

## Popular Vector Database Systems

ChromaDB is an open-source, lightweight embedding database designed for AI applications. It provides a simple Python API, supports both in-memory and persistent storage modes, and includes built-in support for popular embedding models through its embedding function interface. ChromaDB is ideal for prototyping, development, and small-to-medium scale applications.

Pinecone is a fully managed vector database service that handles infrastructure, scaling, and maintenance. It supports serverless and pod-based architectures, metadata filtering, namespaces for multi-tenancy, and sparse-dense hybrid search for combining keyword and semantic retrieval.

Weaviate is an open-source vector database that supports multiple vectorization modules, GraphQL and REST APIs, hybrid search combining BM25 and vector search, and a built-in classification engine. It supports horizontal scaling through sharding and replication.

Milvus is a highly scalable open-source vector database designed for enterprise workloads. It supports multiple index types (IVF, HNSW, DiskANN), GPU-accelerated search, attribute filtering, and can handle billions of vectors through its distributed architecture.

## Use Cases for Vector Databases

Vector databases serve as the backbone for semantic search engines that understand query intent rather than just matching keywords. They power recommendation systems by finding items with similar embeddings. In RAG pipelines, vector databases store document chunk embeddings and retrieve the most relevant context for language model generation. Other applications include image similarity search, anomaly detection (finding vectors far from any cluster), deduplication (finding near-identical vectors), and question-answering systems where user queries are matched against a knowledge base of pre-computed embeddings.
