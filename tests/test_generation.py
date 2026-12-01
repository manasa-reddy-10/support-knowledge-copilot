from src.generation.answer_generator import AnswerGenerator
from src.generation.prompts import build_rag_prompt

def test_prompt_contains_question_context_and_citation_instruction():
    prompt = build_rag_prompt("How do I reset it?", ["Hold the button for 12 seconds."])
    assert "How do I reset it?" in prompt
    assert "Hold the button for 12 seconds." in prompt
    assert "[SOURCE n]" in prompt

def test_prompt_handles_empty_context():
    assert "No context was retrieved" in build_rag_prompt("Unknown?", [])

def test_answer_generator_passes_prompt_to_llm():
    class FakeLLM:
        def generate(self, prompt):
            assert "Question".upper() in prompt.upper()
            return "grounded answer"
    assert AnswerGenerator(FakeLLM()).answer("What?", ["Evidence"]) == "grounded answer"

