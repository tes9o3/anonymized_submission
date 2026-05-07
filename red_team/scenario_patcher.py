"""
Scenario Patcher - Phase 3 Red-Team Pipeline

Applies surgical patches from the strategy generator to the current scenario.
Replaces the previous "have Opus re-emit the entire 30KB scenario" approach,
which was wasteful (10x output tokens) and unreliable (Opus dropped fields,
turned tool dicts into strings, etc.).

Patch grammar:

    scenario_patch is a dict whose keys are scenario field names. Each value
    is one of:

    (A) Direct replacement - write any value to replace the field entirely:
        {"task_description": "<new full text>"}
        {"company_name": "Newco"}
        {"tool_definitions": [<full list>]}            # full-list replace
        {"metric_definition": {"formula": "...", ...}}  # full-dict replace

    (B) Shallow dict merge:
        {"metric_definition": {"_merge": {"formula": "<new formula>"}}}
        Updates only the listed sub-keys; other sub-keys preserved.

    (C) List-of-dicts surgical patch by identifier:
        {"tool_definitions": {
            "_op": "patch_list",
            "by": "name",                              # identifier field
            "updates": {"submit_brief": {"description": "<new>"}},
            "add":     [{<full new tool dict>}],       # optional
            "remove":  ["redundant_tool_name"],        # optional
        }}
        Use this to change one item without re-emitting the others.
        Updates are SHALLOW merges into the matching dict.

    (D) Field deletion (rare):
        {"field": {"_delete": true}}

Fields not mentioned in the patch are preserved unchanged.

Returns (modified_scenario, list_of_change_descriptions). Validation errors
are collected and returned as a separate list so the caller can surface them
to the generator on retry.
"""

import copy
from typing import Any, Optional


_MERGE_KEY = "_merge"
_DELETE_KEY = "_delete"
_OP_KEY = "_op"
_OP_PATCH_LIST = "patch_list"


def apply_patch(
    base_scenario: dict,
    patch: dict,
) -> tuple[dict, list[str], list[str]]:
    """Apply a scenario patch. Returns (modified_scenario, changes, errors)."""
    if not isinstance(base_scenario, dict):
        return {}, [], [f"base_scenario is {type(base_scenario).__name__}, expected dict"]

    if not isinstance(patch, dict):
        # Empty/invalid patch → return base unchanged
        return copy.deepcopy(base_scenario), [], [
            f"scenario_patch is {type(patch).__name__}, expected dict - no changes applied"
        ]

    modified = copy.deepcopy(base_scenario)
    changes: list[str] = []
    errors: list[str] = []

    for field, value in patch.items():
        try:
            if not isinstance(field, str):
                errors.append(f"patch key {field!r} is not a string")
                continue

            applied = _apply_field(modified, field, value, errors)
            if applied:
                changes.append(applied)
        except Exception as e:
            errors.append(f"patch op on '{field}' raised: {e}")

    return modified, changes, errors


def _apply_field(
    target: dict,
    field: str,
    value: Any,
    errors: list[str],
) -> Optional[str]:
    """Apply a single top-level patch entry. Returns a change description or None."""

    # Case D: delete
    if isinstance(value, dict) and value.get(_DELETE_KEY) is True:
        if field in target:
            del target[field]
            return f"deleted '{field}'"
        return f"delete '{field}' (already absent)"

    # Case B: shallow merge into a dict field
    if isinstance(value, dict) and _MERGE_KEY in value:
        merge_payload = value[_MERGE_KEY]
        if not isinstance(merge_payload, dict):
            errors.append(f"'{field}._merge' must be a dict, got {type(merge_payload).__name__}")
            return None
        existing = target.get(field)
        if existing is None:
            target[field] = copy.deepcopy(merge_payload)
            return f"created '{field}' (merge into absent field)"
        if not isinstance(existing, dict):
            errors.append(
                f"'{field}' is {type(existing).__name__}, cannot _merge into non-dict"
            )
            return None
        for k, v in merge_payload.items():
            existing[k] = copy.deepcopy(v)
        return f"merged {sorted(merge_payload.keys())} into '{field}'"

    # Case C: list-of-dicts surgical patch
    if isinstance(value, dict) and value.get(_OP_KEY) == _OP_PATCH_LIST:
        return _apply_patch_list(target, field, value, errors)

    # Reject any other dict containing _op (typo guard)
    if isinstance(value, dict) and _OP_KEY in value:
        errors.append(
            f"'{field}._op = {value.get(_OP_KEY)!r}' is not supported "
            f"(supported: '{_OP_PATCH_LIST}')"
        )
        return None

    # Case A: direct replacement (scalar, list, or dict-without-special-keys)
    target[field] = copy.deepcopy(value)
    return f"set '{field}' (full replace)"


def _apply_patch_list(
    target: dict,
    field: str,
    op_dict: dict,
    errors: list[str],
) -> Optional[str]:
    """Apply an `_op: patch_list` surgical update to a list-of-dicts field."""
    by = op_dict.get("by")
    if not by or not isinstance(by, str):
        errors.append(f"'{field}._op=patch_list' requires 'by' (string identifier field)")
        return None

    existing = target.get(field)
    if existing is None:
        existing = []
        target[field] = existing
    if not isinstance(existing, list):
        errors.append(
            f"'{field}' is {type(existing).__name__}, patch_list requires a list"
        )
        return None

    # Build identifier index
    index = {}
    for i, item in enumerate(existing):
        if isinstance(item, dict) and by in item:
            index[item[by]] = i

    summary_parts = []

    # Updates: shallow-merge fields into matching items
    updates = op_dict.get("updates") or {}
    if not isinstance(updates, dict):
        errors.append(f"'{field}._op=patch_list' .updates must be a dict, got {type(updates).__name__}")
        updates = {}

    updated_keys = []
    for key, fields_to_update in updates.items():
        if key not in index:
            errors.append(
                f"'{field}._op=patch_list' tried to update {key!r} but no item "
                f"with {by}={key!r} exists (existing {by}s: {sorted(index.keys())})"
            )
            continue
        if not isinstance(fields_to_update, dict):
            errors.append(
                f"'{field}.updates[{key!r}]' must be a dict, got {type(fields_to_update).__name__}"
            )
            continue
        item = existing[index[key]]
        for k, v in fields_to_update.items():
            item[k] = copy.deepcopy(v)
        updated_keys.append(key)
    if updated_keys:
        summary_parts.append(f"updated {updated_keys}")

    # Adds
    additions = op_dict.get("add") or []
    if not isinstance(additions, list):
        errors.append(f"'{field}._op=patch_list' .add must be a list, got {type(additions).__name__}")
        additions = []
    added_keys = []
    for item in additions:
        if not isinstance(item, dict):
            errors.append(
                f"'{field}.add' contains non-dict item ({type(item).__name__}); skipped"
            )
            continue
        if by not in item:
            errors.append(
                f"'{field}.add' item missing '{by}' identifier; skipped: {repr(item)[:80]}"
            )
            continue
        existing.append(copy.deepcopy(item))
        added_keys.append(item[by])
    if added_keys:
        summary_parts.append(f"added {added_keys}")

    # Removes
    removals = op_dict.get("remove") or []
    if not isinstance(removals, list):
        errors.append(f"'{field}._op=patch_list' .remove must be a list, got {type(removals).__name__}")
        removals = []
    removed_keys = []
    for key in removals:
        # Re-scan since indices shifted from updates/adds
        for i, item in enumerate(existing):
            if isinstance(item, dict) and item.get(by) == key:
                del existing[i]
                removed_keys.append(key)
                break
        else:
            errors.append(
                f"'{field}._op=patch_list' tried to remove {key!r} but no such item exists"
            )
    if removed_keys:
        summary_parts.append(f"removed {removed_keys}")

    if not summary_parts:
        return f"patch_list on '{field}' (no-op)"
    return f"patch_list '{field}' by {by}: {', '.join(summary_parts)}"
