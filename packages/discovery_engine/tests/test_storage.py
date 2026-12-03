from apps.api.storage import SqlAlchemyRepository


def test_sqlalchemy_repository_allows_the_same_entity_id_across_kinds(tmp_path):
    store = SqlAlchemyRepository(f"sqlite:///{(tmp_path / 'store.db').as_posix()}")

    store.save_compound({"compound_id": "cmp-1", "screening_id": "screen-1", "valid": True})
    store.save_decision({"compound_id": "cmp-1", "overall_verdict": "abstain"})

    assert store.get_compound("cmp-1")["screening_id"] == "screen-1"
    assert store.get_decision("cmp-1")["overall_verdict"] == "abstain"


def test_sqlalchemy_repository_merges_repeated_entities(tmp_path):
    store = SqlAlchemyRepository(f"sqlite:///{(tmp_path / 'store.db').as_posix()}")

    store.save_decision({"compound_id": "cmp-1", "overall_verdict": "abstain"})
    store.save_decision({"compound_id": "cmp-1", "overall_verdict": "review"})

    assert store.get_decision("cmp-1")["overall_verdict"] == "review"
