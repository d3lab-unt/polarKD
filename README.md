# PolarKD

> **🆕 Update:** The new, updated version, **PolarKDv2** (LLM-based causal discovery on top of PolarKD), is now available in the [`PolarDS 2026`](./PolarDS%202026/) folder. See its [README](./PolarDS%202026/README.md) for setup and usage. The documentation below is for the previous version.

A local, private, and intelligent system to extract keywords and semantic relationships from uploaded research PDFs and generate an interactive Knowledge Graph.
Built with Streamlit, Neo4j, Ollama, GPT-4o-mini, and PyVis.

## Abstract
Much of the knowledge about data sources, methods, and findings in polar science is locked within unstructured PDF publications, making it difficult to trace datasets, reproduce analyses, or integrate insights across disciplines. This lack of structured access to research outputs hampers the FAIR principles of findability, accessibility, interoperability, and reusability that are central to accelerating discoveries in polar informatics. To address this gap, we present a Polar Knowledge Discovery (PolarKD) toolkit that automatically extracts dataset references and constructs knowledge graphs from scientific papers. By transforming literature into structured, machine-interpretable knowledge, our approach enables researchers to rapidly identify relevant datasets, uncover connections among studies, and build a foundation for integrating geospatial AI and machine learning methods.

Knowledge graphs built from scientific literature capture how concepts are *related*, but their edges are semantic, not causal. This toolkit transforms literature-derived knowledge graphs into causally meaningful structures: an LLM filters knowledge-graph nodes down to a vetted set of candidate causal variables, and a suite of ten statistical causal-discovery methods, applied to real observational data from the same domain, independently recovers the causal structure among them.

<p align="center">
  <img src="https://github.com/d3lab-unt/polarKD/blob/main/PolarDS%202026/Frontend/images/01_landing.png" width="80%">
  <br>
  <em>Figure 1: The toolkit's landing view: PDF ingestion, Q&A, Knowledge Graph, and Causal Graph in a single workspace.</em>
</p>

<p align="center">
  <img src="https://github.com/d3lab-unt/polarKD/blob/main/PolarDS%202026/Frontend/images/CG_LLM_Framework.png" width="80%">
  <br>
  <em>Figure 2: Overview of the proposed framework.</em>
</p>


## Cite our Work
If you use our code, please cite the work:

@inproceedings{masud2026llm,
  title={LLM-based Causal Discovery from Scientific Literature},
  author={Masud, Khawja Imran and Kachhadiya, Aeshwa and Sharma, Sharad and Ali, Sahara},
  booktitle={Proceedings of the 2nd ACM SIGSPATIAL International Workshop on Polar Data Science},
  pages={25--28},
  year={2026}
}


@inproceedings{dugyala2025llm,
  title={LLM-Enhanced Knowledge Discovery for Polar Data Science},
  author={Dugyala, Ajith Kumar and Varanasi, Harini and Ali, Sahara},
  booktitle={Proceedings of the 1st ACM SIGSPATIAL International Workshop on Polar Data Science},
  pages={1--4},
  year={2025}
}



