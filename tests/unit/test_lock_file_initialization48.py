from __future__ import annotations

from kb.converter.global_inflight import _open_lock_file, _try_lock, _unlock


def test_opening_a_locked_empty_slot_never_writes_before_acquiring_its_lock(tmp_path):
    path = tmp_path / 'slot.lock'
    with _open_lock_file(path) as owner:
        assert _try_lock(owner)
        try:
            owner.truncate(0)
            with _open_lock_file(path) as contender:
                assert path.stat().st_size == 0
                assert not _try_lock(contender)
        finally:
            _unlock(owner)
    with _open_lock_file(path) as contender:
        assert _try_lock(contender)
        _unlock(contender)
