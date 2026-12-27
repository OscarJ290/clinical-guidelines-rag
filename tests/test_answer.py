import json

import pytest

from backend.answer import NOT_FOUND, SCHEMA, ModelError, build_prompt, write_answer


def reply(*statements, answered=True):
    return json.dumps(
        {"answered": answered, "statements": [dict(zip(("text", "passage", "quote"), s)) for s in statements]}
    )


GOOD = ("Bebe agua cada dos horas.", 1, "beber agua cada dos horas durante una caminata")


def ask(fake_client, passages, *replies):
    client = fake_client(*replies)
    return write_answer(client, "claude-haiku-5-5", "¿Cada cuánto bebo agua?", passages), client


def test_a_supported_statement_becomes_the_answer(fake_client, model_reply, passages):
    answer, client = ask(fake_client, passages, model_reply(reply(GOOD)))
    assert answer.answered
    assert answer.text == "Bebe agua cada dos horas. [1]"
    assert answer.cost_usd == pytest.approx((2000 * 0.10 + 300 * 0.50) / 1e6)
    request = client.requests[0]
    assert request["output_config"]["format"]["schema"] is SCHEMA
    # Current models refuse these parameters.
    assert not {"temperature", "top_p", "thinking", "tool_choice"} & set(request)


@pytest.mark.parametrize(
    "statement",
    [
        ("Bebe cada hora.", 1, "beber agua cada hora durante una caminata"),  # changed words
        ("Bebe agua.", 2, "beber agua cada dos horas durante una caminata"),  # quote from another passage
        ("Bebe agua.", 9, "beber agua cada dos horas durante una caminata"),  # passage that was not sent
        ("Bebe agua.", 0, "beber agua cada dos horas durante una caminata"),
        ("Bebe agua.", 1, "agua"),  # too short to prove anything
        ("Bebe agua.", 1, ""),
    ],
)
def test_a_statement_without_proof_is_taken_out(fake_client, model_reply, passages, statement):
    answer, _ = ask(fake_client, passages, model_reply(reply(GOOD, statement)))
    assert [s.text for s in answer.statements] == [GOOD[0]]
    assert answer.unsupported == [statement[0]]


def test_an_answer_with_no_proof_at_all_is_not_an_answer(fake_client, model_reply, passages):
    answer, _ = ask(fake_client, passages, model_reply(reply(("Toma aspirina.", 1, "tomar una aspirina diaria"))))
    assert not answer.answered
    assert answer.text == NOT_FOUND
    assert answer.unsupported == ["Toma aspirina."]


def test_spaces_lost_by_the_pdf_do_not_break_a_quote(fake_client, model_reply, passages):
    quote = "BEBER AGUA cadados horas, durante una caminata"
    answer, _ = ask(fake_client, passages, model_reply(reply(("Bebe agua.", 1, quote))))
    assert answer.answered


def test_the_model_can_say_that_it_does_not_know(fake_client, model_reply, passages):
    answer, _ = ask(fake_client, passages, model_reply(reply(answered=False)))
    assert answer.text == NOT_FOUND and not answer.unsupported


def test_a_reply_that_breaks_the_schema_is_asked_again(fake_client, model_reply, passages):
    broken = model_reply("{", stop_reason="schema_enforcement_failed")
    answer, client = ask(fake_client, passages, broken, model_reply(reply(GOOD)))
    assert answer.answered and len(client.requests) == 2
    assert answer.input_tokens == 4000


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_an_unfinished_reply_is_an_error(fake_client, model_reply, passages, stop_reason):
    with pytest.raises(ModelError, match=stop_reason):
        ask(fake_client, passages, model_reply(reply(GOOD), stop_reason=stop_reason))


def test_text_that_is_not_json_is_an_error(fake_client, model_reply, passages):
    with pytest.raises(ModelError, match="JSON"):
        ask(fake_client, passages, model_reply("Lo siento"))


def test_the_prompt_numbers_the_passages_and_names_the_guideline(passages):
    prompt = build_prompt("¿Cuánto pesa?", passages[:2])
    assert '<fragmento numero="2" guia="DEMO-001-26" titulo="Hidratación en caminatas" pagina="9">' in prompt
    assert prompt.endswith("<pregunta>\n¿Cuánto pesa?\n</pregunta>")
