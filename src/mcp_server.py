"""MCP server over the retrieval pipeline.

Like ``src.api``, this module only describes a front end. It never loads
files and never imports the command line: the retriever it serves is
built elsewhere (see ``src.wiring``) and handed to ``RagMcpServer``.
"""

from mcp.server.mcpserver import MCPServer

from src.models import (
    MinimalSearchResults,
    NonBlankText,
    PositiveInteger,
    UnansweredQuestion,
)
from src.retrieval import QuestionRetriever


class RagMcpServer:
    """The MCP server: one ``search`` tool over the retriever it is given.

    There is no answer tool on purpose. The client model reads the
    retrieved sources and writes the answer itself.
    """

    INSTRUCTIONS = (
        "Searches an indexed corpus and returns the passages most likely "
        "to answer a question, as file paths with character ranges."
    )

    def __init__(self, question_retriever: QuestionRetriever) -> None:
        """Create the server and register its tools.

        Args:
            question_retriever: Searches the index loaded at startup.
        """
        self._question_retriever = question_retriever

        self.server: MCPServer = MCPServer(
            name="rag-search",
            instructions=self.INSTRUCTIONS,
        )
        self.server.add_tool(self.search)

    def search(
        self,
        question: NonBlankText,
        k: PositiveInteger = 5,
    ) -> MinimalSearchResults:
        """Find the passages of the corpus most relevant to a question.

        Each result is a source: a file path and the end-exclusive range
        of characters that holds the passage. Results are best first.

        Args:
            question: The question, in natural language.
            k: How many sources to return.
        """
        return self._question_retriever.search(
            question=UnansweredQuestion(question=question),
            k=k,
        )
