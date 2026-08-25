from __future__ import annotations

from rosclaw_memory.contracts import (
    AuthorityDecisionReceiptV1,
    ExecutionReceiptV1,
    MemoryDecisionReceiptV1,
    MemoryEvidenceV1,
    PatchProofV1,
)


def make_proof() -> PatchProofV1:
    evidence = MemoryEvidenceV1("h" * 64, "m" * 64, "session-a")
    decision = MemoryDecisionReceiptV1(evidence.receipt_hash(), 1.0, 1.0, "v12", "i" * 64)
    authority = AuthorityDecisionReceiptV1(
        decision.receipt_hash(), "augment", "qualified", "patternlock", "s" * 64
    )
    execution = ExecutionReceiptV1(authority.receipt_hash(), "c" * 64, "a" * 64, "success")
    return PatchProofV1(evidence, decision, authority, execution)


def test_patchproof_chain_verifies() -> None:
    valid, errors = make_proof().verify()
    assert valid
    assert errors == ()


def test_reversed_history_is_not_equivalent() -> None:
    first = MemoryEvidenceV1("a" * 64, "m" * 64, "session-a")
    reversed_history = MemoryEvidenceV1("b" * 64, "m" * 64, "session-a")
    assert first.receipt_hash() != reversed_history.receipt_hash()


def test_wrong_session_changes_receipt_identity() -> None:
    first = MemoryEvidenceV1("a" * 64, "m" * 64, "session-a")
    wrong = MemoryEvidenceV1("a" * 64, "m" * 64, "session-b")
    assert first.receipt_hash() != wrong.receipt_hash()


def test_tampered_chain_fails() -> None:
    proof = make_proof()
    tampered = PatchProofV1(
        proof.memory_evidence,
        proof.memory_decision,
        proof.authority_decision,
        ExecutionReceiptV1("0" * 64, "c" * 64, "a" * 64, "success"),
    )
    valid, errors = tampered.verify()
    assert not valid
    assert errors
