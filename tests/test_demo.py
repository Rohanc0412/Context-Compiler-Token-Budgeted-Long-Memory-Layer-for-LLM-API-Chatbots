from scripts.demo import exercise


def test_review_story(client):
    record = exercise(client)
    assert record["invalid"] == 422 and record["deleted"]
    assert record["prompts"][0]["room"] and not record["prompts"][-1]["room"]
