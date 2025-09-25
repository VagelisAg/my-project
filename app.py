
import os
import argparse
import logging
from typing import List, Optional

from dotenv import load_dotenv

# LangChain + Chroma
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

# Embeddings + LLM (OpenAI). You can swap these with Azure by setting env vars.
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# LCEL bits
from langchain.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


DEFAULT_DATA_DIR = os.environ.get("SCI_FI_DATA_DIR", "data")
PERSIST_DIR = os.environ.get("SCI_FI_DB_DIR", "db/chroma_db")


class SciFiExplorer:
    """A minimal RAG app in a single class."""

    def __init__(
        self,
        data_dir: str = DEFAULT_DATA_DIR,
        persist_dir: str = PERSIST_DIR,
        embedding_model: Optional[OpenAIEmbeddings] = None,
        llm: Optional[ChatOpenAI] = None,
    ):
        self.data_dir = data_dir
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model or OpenAIEmbeddings(
            model=os.environ.get("OPENAI_EMBEDDINGS_MODEL", "text-embedding-3-small"),
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            openai_api_base=os.environ.get("OPENAI_API_BASE"),
        )
        # Keep LLM optional for simple/local testing
        self.llm = llm or ChatOpenAI(
            model=os.environ.get("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=0.2,
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            openai_api_base=os.environ.get("OPENAI_API_BASE"),
        )

        self.vectorstore = None
        self.retriever = None

    # --------------------
    # 1) Ingestion
    # --------------------
    def _load_txt_files(self) -> List[Document]:
        docs = []
        for fname in os.listdir(self.data_dir):
            if fname.lower().endswith(".txt"):
                path = os.path.join(self.data_dir, fname)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                docs.append(Document(page_content=text, metadata={"source": fname}))
        logger.info("Loaded %d .txt files from %s", len(docs), self.data_dir)
        return docs

    def _split_docs(self, docs: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=120,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = splitter.split_documents(docs)
        logger.info("Split into %d chunks", len(chunks))
        return chunks

    # --------------------
    # 2) Vector DB
    # --------------------
    def build_or_load_db(self, force_rebuild: bool = False) -> None:
        """Create (or load) a persistent Chroma DB."""
        if force_rebuild and os.path.isdir(self.persist_dir):
            logger.info("Force rebuild: removing existing DB at %s", self.persist_dir)
            # a tiny, safe cleanup for the persist dir
            import shutil
            shutil.rmtree(self.persist_dir, ignore_errors=True)

        if os.path.exists(self.persist_dir) and len(os.listdir(self.persist_dir)) > 0 and not force_rebuild:
            logger.info("Loading existing Chroma DB from %s", self.persist_dir)
            self.vectorstore = Chroma(
                embedding_function=self.embedding_model,
                persist_directory=self.persist_dir,
            )
        else:
            logger.info("Building new Chroma DB at %s", self.persist_dir)
            docs = self._load_txt_files()
            chunks = self._split_docs(docs)
            self.vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embedding_model,
                persist_directory=self.persist_dir,
            )
            self.vectorstore.persist()

        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

    # --------------------
    # 3) RAG Chain (LCEL)
    # --------------------
    def _join_docs(self, docs: List[Document]) -> str:
        return "\n\n".join([f"[Source: {d.metadata.get('source','unknown')}]\n{d.page_content}" for d in docs])

    def _make_chain(self):
        if self.retriever is None:
            raise RuntimeError("Call build_or_load_db() first.")

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful creative assistant and literary analyst.\n"
                       "Base your answers ONLY on the provided context from classic sci‑fi stories.\n"
                       "If the answer is not in the context, say you don't know and suggest a more precise query."),
            ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer succinctly in 3-6 sentences.")
        ])

        # Build LCEL chain: question -> retrieve -> prompt -> llm -> text
        chain = {
            "context": self.retriever | RunnableLambda(self._join_docs),
            "question": RunnablePassthrough()
        } | prompt | self.llm | StrOutputParser()

        return chain

    # --------------------
    # 4) Public API
    # --------------------
    def ask(self, question: str) -> str:
        if self.retriever is None:
            self.build_or_load_db()
        logger.info("Query received: %s", question)
        chain = self._make_chain()
        answer = chain.invoke(question)
        return answer


def main():
    parser = argparse.ArgumentParser(description="Sci‑Fi Concept Explorer (minimal RAG)")
    parser.add_argument("--data_dir", default=DEFAULT_DATA_DIR, help="Folder with .txt sci‑fi stories")
    parser.add_argument("--persist_dir", default=PERSIST_DIR, help="Chroma DB folder for persistence")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the vector DB")
    args = parser.parse_args()

    explorer = SciFiExplorer(data_dir=args.data_dir, persist_dir=args.persist_dir)
    explorer.build_or_load_db(force_rebuild=args.rebuild)

    print("\nSci‑Fi Concept Explorer — ask anything about your stories. Type 'exit' to quit.\n")
    while True:
        try:
            q = input("Your question > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        try:
            print("\n" + explorer.ask(q) + "\n")
        except Exception as e:
            logger.exception("Error while answering: %s", e)
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
