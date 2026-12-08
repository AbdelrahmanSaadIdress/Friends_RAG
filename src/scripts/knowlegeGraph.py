import os
import base64
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_neo4j import GraphCypherQAChain
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

from stores.graphdb.GraphDBProviderFactory import GraphDBProviderFactory
from controllers.VectorIndexController import VectorIndexController
from helpers import get_settings
from .prompts import (
    Summarize_Group_Video_Chunks_CAPTIONS,
    Summarize_Group_Video_Chunks_SUBTITLES,
    Answer_Validity_Prompt,
    USER_QUERY_REWRITE_PROMPT,
    CYPHER_GENERATION_RESTRICTED_PROMPT,
)

load_dotenv()

logger = logging.getLogger("KnowledgeGraph")

RAG_ANSWER_PROMPT = ChatPromptTemplate.from_template(
    "Answer the question based only on the following context. "
    "If you cannot answer the question, say 'I don't know'.\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)

CHARACTERS = [
    "Monica Geller",
    "Ross Geller",
    "Rachel Green",
    "Chandler Bing",
    "Phoebe Buffay",
    "Joey Tribbiani",
]


class KnowledgeGraph:
    def __init__(self, llm, client):
        # llm    -> multimodal model (used to re-watch video chunks)
        # client -> text model (summaries, graph extraction, Cypher, validation)
        self.llm = llm
        self.client = client

        graph_db_provider = GraphDBProviderFactory(get_settings()).create()
        self.graph_client = graph_db_provider.graph

        self.vector_db = VectorIndexController.from_settings(get_settings())

        self.document_to_graph_agent = LLMGraphTransformer(
            llm=self.client,
            allowed_nodes=[],
            allowed_relationships=[],
            ignore_tool_usage=True,
        )

        # Paths used by revisit_video_chunk (set these in your .env)
        self.episodes_dir = Path(os.getenv("EPISODES_SPLITTED_DIR", "data/episodes_splitted"))
        self.meta_dir = Path(os.getenv("META_DIR", "data/meta"))

    # ------------------------------------------------------------------ #
    # Chunking / summarizing
    # ------------------------------------------------------------------ #
    def chunk_text(self, text: str, size: int = 512, overlap: int = 256,
                method: str = "recursive", metadata=None):
        if not text:
            return []

        if method == "fixed":
            splitter = CharacterTextSplitter(
                separator="", chunk_size=size, chunk_overlap=overlap, keep_separator=False
            )
        elif method == "recursive":
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", " ", ""]
            )
        else:
            raise ValueError(f"Unknown chunking method: {method}. Use 'fixed' or 'recursive'.")

        base_metadata = metadata or {}
        documents = []
        for i, chunk in enumerate(splitter.split_text(text)):
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        **base_metadata,
                        "sub_chunk_index": i,
                        "chunk_size": len(chunk),
                        "chunking_method": method,
                    },
                )
            )
        return documents

    def generate_summary(self, text, prompt_template):
        chain = prompt_template | self.client
        return chain.invoke({"text": text}).content

    # ------------------------------------------------------------------ #
    # Storing (graph + vector DB)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _annotate_relationships(graph_documents, extra: dict = None):
        """Copy the source chunk's metadata onto every extracted relationship."""
        for gd in graph_documents:
            meta = gd.source.metadata if gd.source else {}
            for rel in gd.relationships:
                rel.properties["time_steps"] = meta.get("time_steps", "N/A")
                rel.properties["video_name"] = meta.get("video_name", "N/A")
                rel.properties["type"] = meta.get("type", "N/A")
                if "chunk_index" in meta:
                    rel.properties["chunk_index"] = meta["chunk_index"]
                if extra:
                    rel.properties.update(extra)

    def _store_docs(self, docs, max_graph_docs: int = None):
        """Store a list of Documents in BOTH Neo4j and the vector DB.

        max_graph_docs: optional cap on how many docs are sent to the graph
        (useful while testing, since each doc costs one LLM call).
        """
        if not docs:
            return

        # ---- graph ----
        graph_docs_input = docs[:max_graph_docs] if max_graph_docs else docs
        try:
            graph_documents = self.document_to_graph_agent.convert_to_graph_documents(graph_docs_input)
            self._annotate_relationships(graph_documents)
            nodes = sum(len(d.nodes) for d in graph_documents)
            rels = sum(len(d.relationships) for d in graph_documents)
            logger.info(f"Extracted {nodes} nodes and {rels} relationships.")
            self.graph_client.add_graph_documents(graph_documents, include_source=True)
        except Exception as e:
            # don't lose the vector indexing if graph extraction fails
            logger.error(f"Graph storage failed: {e}")

        # ---- vector db ----
        self.vector_db.index_chunks(
            [d.page_content for d in docs],
            metadatas=[d.metadata for d in docs],
        )

    def process_one_epiosde(self, all_chunks, num_of_group=5, max_graph_docs: int = None):
        chunks = list(all_chunks.values())  # keep original order
        merged_chunks_jsons = []

        for g, i in enumerate(range(0, len(chunks), num_of_group)):
            group = chunks[i:i + num_of_group]
            video_name = group[0]["episode"]
            group_time = f'{group[0]["start_time"]} - {group[-1]["end_time"]}'

            merged_caption = f"Episode name: {video_name}\n"
            merged_subtitle = f"Episode name: {video_name}\n"
            for j, c in enumerate(group):
                header = f"Chunk {j+1}:\ntime_steps: {c['start_time']} - {c['end_time']}\n"
                merged_caption += f"{header}{c['caption']}\n"
                merged_subtitle += f"{header}{c['subtitles']}\n"

            try:
                caption_summary = self.generate_summary(merged_caption, Summarize_Group_Video_Chunks_CAPTIONS)
                subtitle_summary = self.generate_summary(merged_subtitle, Summarize_Group_Video_Chunks_SUBTITLES)
            except Exception as e:
                raise RuntimeError(f"Error generating summary for group {g}: {e}")

            docs_to_store = []

            # 1) summaries
            for text, typ in [(caption_summary, "caption_summary"),
                            (subtitle_summary, "subtitle_summary")]:
                docs_to_store += self.chunk_text(text, metadata={
                    "video_name": video_name,
                    "type": typ,
                    "group_index": g,
                    "time_steps": group_time,
                })

            # 2) individual chunks (captions + subtitles)
            for j, c in enumerate(group):
                global_idx = i + j  # index in the whole episode
                chunk_time = f'{c["start_time"]} - {c["end_time"]}'
                for text, typ in [(c["caption"], "caption"),
                                  (c["subtitles"], "subtitles")]:
                    docs_to_store += self.chunk_text(text, metadata={
                        "video_name": video_name,
                        "type": typ,
                        "group_index": g,
                        "chunk_index": global_idx,
                        "time_steps": chunk_time,
                    })

            self._store_docs(docs_to_store, max_graph_docs=max_graph_docs)

            merged_chunks_jsons.append({
                **{f"chunk_{j+1}": c for j, c in enumerate(group)},
                "caption_summary": caption_summary,
                "subtitle_summary": subtitle_summary,
            })

        return merged_chunks_jsons

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def _validate_answer(self, question: str, answer: str) -> bool:
        """Uses an LLM to check that the answer is actually useful."""
        chain = Answer_Validity_Prompt | self.client | StrOutputParser()
        result = chain.invoke({"question": question, "answer": answer})
        return result.strip().upper().startswith("VALID")

    # ------------------------------------------------------------------ #
    # Querying
    # ------------------------------------------------------------------ #
    def _build_cypher_chain(self, restricted: bool):
        kwargs = dict(
            llm=self.client,
            graph=self.graph_client,
            return_intermediate_steps=True,
            allow_dangerous_requests=True,
            verbose=True,
        )
        if restricted:
            kwargs["cypher_prompt"] = CYPHER_GENERATION_RESTRICTED_PROMPT
        return GraphCypherQAChain.from_llm(**kwargs)

    @staticmethod
    def _extract_cypher(result):
        """Return the generated Cypher from a GraphCypherQAChain result, if any."""
        if not result:
            return None
        for step in result.get("intermediate_steps", []):
            if isinstance(step, dict) and "query" in step:
                return step["query"]
        return None

    def naive_query(self, query: str):
        """Plain text-to-Cypher QA with the restricted prompt (no fallback)."""
        logger.info(f"Querying: {query}")
        chain = self._build_cypher_chain(restricted=True)
        result = chain.invoke({"query": query})
        return result["result"], result

    def _rewrite_query(self, query: str, num_candidates: int):
        schema = self.graph_client.schema
        try:
            chain = USER_QUERY_REWRITE_PROMPT | self.client | JsonOutputParser()
            rewritten = chain.invoke(
                {"question": query, "schema": schema, "num_candidates": num_candidates}
            )
        except Exception as e:
            logger.warning(f"Query rewrite failed ({e}); using the original query.")
            return [query], query

        if isinstance(rewritten, dict):
            candidates = rewritten.get("candidate_queries") or [query]
            refined = rewritten.get("refined_query") or query
            return candidates, refined
        return [query], query

    def _vector_search(self, query: str, limit: int):
        """Normalize vector DB hits to a list of payload dicts.

        Adapt this if your VectorIndexController.search returns another shape.
        """
        hits = self.vector_db.search(query, limit=limit)
        payloads = []
        for h in hits:
            payload = getattr(h, "payload", None)
            if payload is None and isinstance(h, dict):
                payload = h
            if payload:
                payloads.append(payload)
        return payloads

    def query(self, query: str, limit: int = 3, num_candidates: int = 2):
        """
        Hybrid query:
        Graph -> revisit video chunks -> vector RAG -> graph update (learning)
        """
        logger.info(f"Querying: {query}")

        candidate_queries, refined_query = self._rewrite_query(query, num_candidates)
        logger.info(f"Candidate queries: {candidate_queries}")

        cypher_chain = self._build_cypher_chain(restricted=False)
        restricted_chain = self._build_cypher_chain(restricted=True)

        # ---- 1) try the graph with each candidate query ----
        answer, result = None, {}
        for i, cand in enumerate(candidate_queries):
            logger.info(f"Trying candidate {i+1}/{len(candidate_queries)}: {cand}")
            for chain in (cypher_chain, restricted_chain):
                try:
                    result = chain.invoke({"query": cand})
                except Exception as e:
                    logger.warning(f"Cypher chain failed: {e}")
                    continue
                answer = result.get("result")
                if answer and self._validate_answer(refined_query, answer):
                    logger.info(f"Valid graph answer found with candidate {i+1}")
                    return answer, result

        # ---- 2) vector search ----
        logger.info(f"Graph answer ({answer!r}) insufficient; falling back to vector DB...")
        payloads = self._vector_search(refined_query, limit=limit)

        context_parts, known_chunks, seen = [], [], set()
        for p in payloads:
            text = p.get("text") or p.get("page_content", "")
            time_steps = p.get("time_steps", "Unknown Time")
            video = p.get("video_name", "Unknown Video")
            context_parts.append(f"Video: {video}\nTime: {time_steps}\nContent: {text}")

            video_name, chunk_index = p.get("video_name"), p.get("chunk_index")
            # chunk_index can legitimately be 0, so compare with None
            if video_name and chunk_index is not None and (video_name, chunk_index) not in seen:
                seen.add((video_name, chunk_index))
                known_chunks.append((video_name, chunk_index, p))

        context = "\n---\n".join(context_parts)
        if not context:
            return "I don't know.", result

        # ---- 3) re-watch the most relevant video chunks ----
        logger.info("Revisiting video chunks...")
        for video_name, chunk_index, metadata in known_chunks:
            try:
                new_caption = self.revisit_video_chunk(refined_query, video_name, chunk_index)
            except Exception as e:
                logger.warning(f"Could not revisit {video_name} chunk {chunk_index}: {e}")
                continue

            response = (RAG_ANSWER_PROMPT | self.client).invoke(
                {"context": new_caption, "question": refined_query}
            )
            revisit_answer = response.content

            if self._validate_answer(refined_query, revisit_answer):
                result["context"] = new_caption
                result["result"] = revisit_answer
                self._update_graph(
                    refined_query, revisit_answer, new_caption,
                    metadata=metadata, cypher=self._extract_cypher(result),
                )
                return revisit_answer, result

        # ---- 4) plain RAG over what the vector DB returned ----
        logger.info("Video revisit failed. Falling back to RAG...")
        response = (RAG_ANSWER_PROMPT | self.client).invoke(
            {"context": context, "question": refined_query}
        )
        rag_answer = response.content

        if self._validate_answer(refined_query, rag_answer):
            logger.info("RAG answer is valid. Updating the knowledge graph...")
            primary_metadata = payloads[0] if payloads else {}
            self._update_graph(
                refined_query, rag_answer, context,
                metadata=primary_metadata, cypher=self._extract_cypher(result),
            )
            result["context"] = context
            result["result"] = rag_answer
            return rag_answer, result

        return "I don't know.", result

    # ------------------------------------------------------------------ #
    # Learning: write validated answers back into the graph
    # ------------------------------------------------------------------ #
    def _update_graph(self, question: str, answer: str, context: str,
                    metadata: dict = None, cypher: str = None):
        text_to_extract = self._build_graph_extraction_prompt(question, answer, context, cypher)

        doc_metadata = {"source": "rag_learning"}
        if metadata:
            for key in ["video_name", "time_steps", "chunk_id", "chunk_index", "type"]:
                if key in metadata:
                    doc_metadata[key] = metadata[key]

        documents = [Document(page_content=text_to_extract, metadata=doc_metadata)]
        graph_documents = self.document_to_graph_agent.convert_to_graph_documents(documents)

        if not graph_documents:
            logger.info("No graph data extracted from the answer.")
            return

        self._annotate_relationships(
            graph_documents,
            extra={"source": "rag_learning", "original_question": question},
        )

        nodes = sum(len(d.nodes) for d in graph_documents)
        rels = sum(len(d.relationships) for d in graph_documents)
        logger.info(f"Extracted {nodes} nodes and {rels} relationships from the answer.")

        self.graph_client.add_graph_documents(graph_documents, include_source=True)
        self.graph_client.refresh_schema()

    def _build_graph_extraction_prompt(self, question: str, answer: str,
                                    context: str, cypher: str = None) -> str:
        parts = [
            "# Task: Extract Knowledge Graph Information",
            "",
            "Your goal is to extract entities and relationships that directly answer the user's question.",
            "Focus on creating a graph structure that would allow a graph database query to retrieve this answer.",
            "",
            "## User Question",
            question,
            "",
            "## Verified Answer",
            answer,
            "",
        ]

        if cypher:
            parts += [
                "## Failed Cypher Query (for context)",
                "This query didn't return the answer, so we need to add missing information:",
                cypher,
                "",
            ]

        context_preview = context[:2000] + "..." if len(context) > 2000 else context
        parts += [
            "## Supporting Context",
            context_preview,
            "",
            "## Instructions",
            "1. Identify the main entities mentioned in the question and answer",
            "2. Extract relationships between these entities that capture the answer",
            "3. Focus on factual, specific relationships (e.g., WORE, SAID, INTERACTED_WITH, WAS_IN_SCENE)",
            "4. Include character names, objects, actions, and locations as entities",
            "5. Make sure the extracted graph would allow the original question to be answered via a graph query",
            "",
            "Extract entities and relationships now:",
        ]
        return "\n".join(parts)

    # ------------------------------------------------------------------ #
    # Re-watching a video chunk with the multimodal model
    # ------------------------------------------------------------------ #
    @staticmethod
    def _encode_image(image_path):
        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{encoded}"

    def revisit_video_chunk(self, query: str, video_name: str, chunk_index: int):
        chunk_id = str(chunk_index + 1).zfill(5)
        video_chunk_path = Path(f"{video_name}/chunk_{chunk_id}/{chunk_id}.mp4")
        video_path = self.episodes_dir / video_chunk_path
        logger.info(f"Revisiting video chunk {video_chunk_path}...")

        with open(video_path, "rb") as f:
            video_data = base64.b64encode(f.read()).decode("utf-8")

        content = [{
            "type": "text",
            "text": (
                "## CHARACTER REFERENCE GUIDE\n"
                "Study these reference images carefully. You will use ONLY these names.\n"
                "Match faces by: facial features, overall appearance."
            ),
        }]
        for n, name in enumerate(CHARACTERS, start=1):
            content.append({
                "type": "image_url",
                "image_url": {"url": self._encode_image(str(self.meta_dir / f"{name}.png"))},
            })
            content.append({"type": "text", "text": f"Reference {n}: {name}"})

        content.append({"type": "media", "mime_type": "video/mp4", "data": video_data})
        content.append({
            "type": "text",
            "text": (
                f"## USER QUERY\n{query}\n\n## YOUR TASK\n"
                "Create a detailed caption of this video clip that specifically helps answer "
                "the user's query above. Focus your description on aspects most relevant to the "
                "query while still providing complete context. Prioritize information that "
                f"directly addresses: {query}"
            ),
        })

        response = self.llm.invoke([HumanMessage(content=content)])
        logger.info(f"Revisited {video_chunk_path}. New caption: {response.content}")
        return response.content