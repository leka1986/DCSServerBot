"""Container rows/entries must RENDER, and an unchanged save must not erase them.

THE BLOCKER THIS PINS. ``load_page`` read a container's current value with
``values.get(field.name)``, but ``configgen.collect_current`` fills the LEAF fields only (``leaves()``
excludes :data:`KIND_SEQ` and :data:`KIND_REGEX`). So a seq/regex container's value was ALWAYS
``None``:

* no existing row / regex entry was rendered as an editable input (only the ``<template>`` seed
  appeared);
* a seq's hidden length counter rendered ``f.<path>.__n = 0``, so posting the page UNCHANGED made
  ``apply_form`` truncate the sequence to ``[]`` — SILENT DATA LOSS while the banner still said
  "Saved".

The fix reads the container's value from the DOCUMENT at the container's own path
(``configgen.value_at`` for a seq, ``configgen.regex_value`` for a regex), and the template reads the
per-row value with ``row['values']`` (a bare ``row.values`` resolves to ``dict.values`` — the method —
not the entry's mapping).

The tests drive the REAL application: they render the page, scrape the fields a browser WOULD post
(template contents are inert and stripped), and check the file is byte-identical — plus the page model
must list exactly the operator's own keys, never a fixed sibling or ``DEFAULT``.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from conftest import asgi_client
from services.webservice import configgen
from services.webservice.pages import settings as settings_page
from test_webui_dashboard import BOT_YAML, _build, _hash, _login
from test_webui_settings_scope import node_data, scope_dir  # noqa: F401  (fixtures)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGGEN_JS = REPO_ROOT / "services" / "webservice" / "static" / "configgen.js"
CONFIGGEN_HARNESS = Path(__file__).resolve().parent / "configgen_harness.js"


SEQ_SCHEMA = """\
type: map
nullable: false
mapping:
  rows:
    type: seq
    nullable: false
    sequence:
      - type: map
        nullable: false
        mapping:
          n: {type: int, nullable: false}
"""
SEQ_FIXTURE = "rows:\n  - n: 3\n  - n: 4\n"

REGEX_SCHEMA = """\
type: map
nullable: false
mapping:
  commands:
    type: map
    nullable: false
    mapping:
      regex;(.+):
        type: map
        nullable: false
        mapping:
          name: {type: str, nullable: false, range: {min: 1}}
"""
REGEX_FIXTURE = "commands:\n  greet.user:\n    name: hello\n"

ALLOWEMPTY_SCHEMA = """\
type: map
nullable: false
mapping:
  commands:
    type: map
    nullable: false
    mapping:
      regex;(.+):
        type: map
        nullable: false
        allowempty: true
        mapping:
          name: {type: str, nullable: false, range: {min: 1}}
"""

SIBLING_SCHEMA = """\
type: map
nullable: false
mapping:
  enabled: {type: bool, nullable: false}
  regex;(.+):
    type: map
    nullable: false
    mapping:
      name: {type: str, nullable: false, range: {min: 1}}
"""
SIBLING_FIXTURE = "enabled: true\ngreet:\n  name: hi\n"

TOPREGEX_SCHEMA = """\
type: map
nullable: false
mapping:
  DEFAULT:
    type: map
    nullable: false
    mapping:
      n: {type: int, nullable: false}
  regex;(.+):
    type: map
    nullable: false
    mapping:
      n: {type: int, nullable: false}
"""
TOPREGEX_FIXTURE = "DEFAULT:\n  n: 1\ninst1:\n  n: 2\n"

CHOICE_SCHEMA = """\
schema;a:
  type: seq
  nullable: false
  sequence:
    - {type: str, nullable: false}
schema;b:
  type: map
  nullable: false
  mapping:
    n: {type: int, nullable: false}
type: map
nullable: false
mapping:
  wrap:
    type: map
    nullable: false
    mapping:
      h: {type: any, func: seq_or_map, nullable: false, enum: ['a', 'b']}
"""
CHOICE_FIXTURE = "wrap:\n  h:\n    - x\n"


def _config_dir(tmp_path, body: str, schema_text: str) -> Path:
    """A config dir with the auth ``services/bot.yaml``, the file, AND its schema in ``schemas/``."""
    (tmp_path / "services").mkdir(exist_ok=True)
    (tmp_path / "services" / "bot.yaml").write_text(BOT_YAML, encoding="utf-8")
    (tmp_path / "main.yaml").write_text(body, encoding="utf-8")
    schemas = tmp_path / "schemas"
    schemas.mkdir(exist_ok=True)
    (schemas / "s.yaml").write_text(schema_text, encoding="utf-8")
    return tmp_path


def _app(config_dir, roles=("Admin",)):
    return _build(config_dir, users=[{"username": "staff", "password_hash": _hash(),
                                      "roles": list(roles)}])[0]


@pytest.fixture
def patched(monkeypatch, tmp_path):
    """Point the Settings page at *tmp_path*'s main.yaml + schemas/s.yaml, then return a builder."""
    monkeypatch.setattr(settings_page, "CONFIG_FILE_NAME", "main.yaml")
    monkeypatch.setattr(settings_page, "MAIN_SCHEMA_PATH", str(tmp_path / "schemas" / "s.yaml"))
    return lambda body, schema_text: _config_dir(tmp_path, body, schema_text)


def _csrf_and_revision(page: str) -> tuple[str, str]:
    csrf = re.search('name="_csrf_token" value="([^"]*)"', page).group(1)
    revision = re.search('name="_revision" value="([^"]*)"', page).group(1)
    return csrf, revision


def _without_templates(page: str) -> str:
    """*page* with every ``<template>`` block removed, NESTING-AWARE (a nested template's closing
    tag must not end the outer block)."""
    out: list[str] = []
    index = 0
    while True:
        start = page.find("<template", index)
        if start == -1:
            out.append(page[index:])
            break
        out.append(page[index:start])
        position = page.find(">", start) + 1
        depth = 1
        while depth:
            nxt = page.find("<template", position)
            end = page.find("</template>", position)
            if end == -1:
                position = len(page)
                break
            if nxt != -1 and nxt < end:
                depth += 1
                position = page.find(">", nxt) + 1
            else:
                depth -= 1
                position = end + len("</template>")
        index = position
    return "".join(out)


def _posted_form(page: str) -> dict:
    """Every ``f.`` field a browser WOULD post for *page* — the ``<template>`` contents (inert in a
    real browser) are stripped, so the page's own real inputs are what is reproduced."""
    page = _without_templates(page)
    form = {}
    for tag in re.findall(r"<(?:input|textarea)\b[^>]*>", page):
        name = re.search(r'name="([^"]*)"', tag)
        if not name or not name.group(1).startswith("f."):
            continue
        value = re.search(r'value="([^"]*)"', tag)
        form[name.group(1)] = html.unescape(value.group(1)) if value else ""
    return form


async def _open_and_post(client, page: str, change: dict | None = None) -> str:
    """Post the page's own form (optionally moving fields in *change*); return the landed HTML."""
    csrf, revision = _csrf_and_revision(page)
    form = _posted_form(page)
    form["_csrf_token"] = csrf
    form["_revision"] = revision
    if change:
        form.update(change)
    await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
    return (await client.get(settings_page.SETTINGS_MAIN_PATH)).text


class _Form:
    """A minimal posted-form double: ``multi_items`` like Starlette's, order preserved."""

    def __init__(self, items):
        self._items = list(items)

    def multi_items(self):
        return list(self._items)


def _tree_of(config_dir):
    """The generator tree for *config_dir*'s ``schemas/s.yaml`` — the same tree the page renders from."""
    return configgen.describe(configgen.load_schema(config_dir / "schemas" / "s.yaml",
                                                    schema_files=[]))


@pytest.mark.asyncio
async def test_an_existing_seq_row_renders_its_value_and_the_length_counter(patched):
    """The rows the file carries are editable inputs, and ``__n`` counts them — not 0."""
    config_dir = patched(SEQ_FIXTURE, SEQ_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert 'name="f.rows.__n" value="2"' in page
    assert 'name="f.rows.0.n" value="3"' in page
    assert 'name="f.rows.1.n" value="4"' in page


@pytest.mark.asyncio
async def test_an_unchanged_save_of_a_page_with_seq_rows_is_a_byte_identical_no_op(patched):
    """THE failing case: posting the page UNCHANGED keeps every row (it did not truncate to [])."""
    config_dir = patched(SEQ_FIXTURE, SEQ_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        landed = await _open_and_post(client, page)
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == SEQ_FIXTURE
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_NO_CHANGE


@pytest.mark.asyncio
async def test_a_seq_row_edit_lands_without_touching_the_other_row(patched):
    """A moved row writes; the sibling row is untouched — the container reads AND writes per index."""
    config_dir = patched(SEQ_FIXTURE, SEQ_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        await _open_and_post(client, page, {"f.rows.1.n": "9"})
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == "rows:\n  - n: 3\n  - n: 9\n"


def test_clearing_a_row_value_is_not_silently_dropped(tmp_path, patched):
    """THE write-path blocker, on the exact input the review proved it with.

    ``value_at`` handled only ``*`` for a sequence, so a numeric token against a list returned ``None``:
    the CURRENT value of every posted row leaf read as ``None`` and the "absent current + empty post =
    nothing to change" guard (``apply_form``) then swallowed an operator CLEARING a row value.

        document rows: [{n: 3}, {n: 4}], posted f.rows.__n=2, f.rows.0.n='', f.rows.1.n='9'
        BEFORE: rows: [{n: 3}, {n: 9}]   <- the clear was silently dropped
        AFTER:  rows: [{n: ''}, {n: 9}]  <- the clear lands

    This drives ``apply_form`` directly (the unit the review probed), so it does not depend on the
    schema accepting an empty int — the page's own end-to-end flow is pinned separately below.

    """
    config_dir = patched(SEQ_FIXTURE, SEQ_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.rows.__n", "2"), ("f.rows.0.n", ""), ("f.rows.1.n", "9")])
    configgen.apply_form(document, form, _tree_of(config_dir))
    rows = document["rows"]
    assert len(rows) == 2
    assert rows[0]["n"] != 3, "the cleared row kept its stale value — the clear was swallowed"
    assert rows[0]["n"] == "", f"the clear did not land: {rows[0]!r}"
    assert rows[1]["n"] == 9


@pytest.mark.asyncio
async def test_clearing_a_row_value_through_the_page_lands_and_is_reported_as_saved(patched):
    """The REAL page flow the card names: a row's value is cleared, the save writes it.

    Uses a row of a nullable ``str`` leaf so the cleared (empty) value is schema-legal — the point
    is that the clear is no longer swallowed and reported as "Nothing changed".

    """
    schema = ("type: map\nnullable: false\nmapping:\n  rows:\n    type: seq\n    nullable: false\n"
              "    sequence:\n      - type: map\n        nullable: false\n        mapping:\n"
              "          tag: {type: str}\n")
    config_dir = patched("rows:\n  - tag: a\n  - tag: b\n", schema)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        landed = await _open_and_post(client, page, {"f.rows.0.tag": ""})
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == "rows:\n  - tag: ''\n  - tag: b\n"
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_RESTART


@pytest.mark.asyncio
async def test_an_existing_regex_entry_renders_its_key_and_value(patched):
    """The entry the file carries is an editable input, keyed by its (escaped) free-text key."""
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert 'name="f.commands.greet%2Euser.name" value="hello"' in page
    assert 'name="f.commands.greet%2Euser.__key" value="greet.user"' in page


@pytest.mark.asyncio
async def test_an_unchanged_save_of_a_page_with_regex_entries_is_a_byte_identical_no_op(patched):
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        landed = await _open_and_post(client, page)
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == REGEX_FIXTURE
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_NO_CHANGE


@pytest.mark.asyncio
async def test_removing_a_regex_entry_through_the_page_deletes_it(patched):
    """Adjacent gap 1: removing an EXISTING entry with the X now DELETES it (it used to be a lie).

    A removed row posts neither its ``__key`` echo nor any sub-field, so the save cannot see it
    directly; the container's ``__entries`` companion is what records that the entry was RENDERED, and
    a rendered key with no survivor is a removal. Before this the save reported "Nothing changed"
    while the entry stayed — an operator who deletes an entry and is told nothing changed has been lied
    to.

    """
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        csrf, revision = _csrf_and_revision(page)
        form = _posted_form(page)
        dropped = [k for k in form if k.startswith("f.commands.greet%2Euser.")]
        assert dropped, "the existing entry's fields were not on the page"
        for key in dropped:
            del form[key]
        form["_csrf_token"] = csrf
        form["_revision"] = revision
        await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
        landed = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == "commands: {}\n"
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_RESTART


@pytest.mark.asyncio
async def test_a_new_regex_entry_cannot_clobber_an_existing_one(patched):
    """Adjacent gap 2: a NEW entry whose key matches an existing one is REFUSED, not a silent overwrite.

    The shipped ``configgen.js`` renames a new row's sub-fields onto the typed key, so a new entry
    keyed ``greet.user`` posts ``f.commands.greet%2Euser.name`` — the SAME name the existing entry
    uses — and the save used to overwrite the existing entry while the banner said "Saved". That is
    data loss: the save is now refused and nothing is written.

    """
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        csrf, revision = _csrf_and_revision(page)
        form = _posted_form(page)
        form["f.commands.__key"] = "greet.user"
        form["f.commands.greet%2Euser.name"] = "clobbered"
        form["_csrf_token"] = csrf
        form["_revision"] = revision
        await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
        landed = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == REGEX_FIXTURE
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVE_REFUSED_DUPLICATE_ENTRY


@pytest.mark.asyncio
async def test_a_new_regex_entry_with_a_free_key_is_added(patched):
    """The positive control for gap 2: a new entry whose key is NEW is added, not refused."""
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        csrf, revision = _csrf_and_revision(page)
        form = _posted_form(page)
        form["f.commands.__key"] = "greet.new"
        form["f.commands.greet%2Enew.name"] = "welcome"
        form["_csrf_token"] = csrf
        form["_revision"] = revision
        await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
    after = (config_dir / "main.yaml").read_text(encoding="utf-8")
    assert "greet.new:" in after and "name: welcome" in after
    assert "greet.user:" in after and "name: hello" in after


@pytest.mark.asyncio
async def test_an_unchanged_save_keeps_a_whitespace_keyed_entry_and_its_unknown_sub_keys(patched):
    """A quoted key with leading/trailing spaces is legal YAML; an unchanged save must keep the entry,
    its schema-unknown sub-key and the file byte-identical (the ``__key`` echo test strips both sides)."""
    fixture = 'commands:\n  "  server":\n    name: hi\n    unknown: keep\n'
    config_dir = patched(fixture, ALLOWEMPTY_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        assert 'name="f.commands.  server.__key" value="  server"' in page
        landed = await _open_and_post(client, page)
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == fixture
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_NO_CHANGE


_requires_node = pytest.mark.skipif(shutil.which("node") is None,
                                    reason="node is not installed: the shipped script cannot be run")


@pytest.fixture(scope="module")
def configgen_script() -> dict:
    """The shipped ``configgen.js``'s own answers, driven by the harness over the REAL file."""
    done = subprocess.run(["node", str(CONFIGGEN_HARNESS), str(CONFIGGEN_JS)],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@_requires_node
def test_a_seq_of_maps_can_be_emptied_in_the_shipped_script(configgen_script):
    """Adjacent gap 3: the remove handler empties a seq — zero rows and ``__n`` posts 0.

    Verified against the REAL shipped script: removing a seq's last row does NOT keep an empty row,
    so the length counter reaches 0 and the save truncates the sequence to ``[]``.

    """
    assert configgen_script["seqEmptied"] == {"rows": 0, "count": "0"}


@_requires_node
def test_a_nested_list_inside_a_regex_row_works_in_the_shipped_script(configgen_script):
    """A regex entry whose value is a list: the new row's list gets the typed key, its Add/remove
    act on the nearest list, and the outer regex row's X still removes the whole row."""
    nested = configgen_script["nestedList"]
    assert nested["afterAdd"] == {"rows": 2, "names": ["f.exemptions.Su-27", "f.exemptions.Su-27"]}
    assert nested["afterRemove"] == {"rows": 1, "names": ["f.exemptions.Su-27"]}
    assert nested["outerRowRemoved"] is True
    assert nested["wrapped"] is True


@_requires_node
def test_nested_regex_renaming_works_at_depth_in_the_shipped_script(configgen_script):
    """The outer key renames only the outer placeholder; the nested key renames only its own token."""
    nested = configgen_script["nestedRegex"]
    assert nested["templateNamesAfterOuter"] == [
        "f.roles.12345.__key", "f.roles.12345.__KEY__1__.message"]
    assert nested["nestedNames"] == [
        "f.roles.12345.__key", "f.roles.12345.on_add.message"]
    assert nested["outerNames"] == [
        "f.roles.__key", "f.roles.12345.__key", "f.roles.12345.on_add.message"]
    assert nested["attrAfter"] == "roles.12345"
    assert nested["wrapped"] is True
    assert nested["outerStillThere"] is True
    assert nested["nestedRowsAfterRemove"] == 0


@_requires_node
def test_nested_seq_remove_renumber_and_add_clear_work_in_the_shipped_script(configgen_script):
    nested = configgen_script["nestedSeq"]
    assert nested["afterKey"]["attr"] == "roles.12345.settings"
    assert nested["afterKey"]["names"] == [
        "f.roles.12345.settings.__n",
        "f.roles.12345.settings.0.value",
        "f.roles.12345.settings.1.value",
    ]
    assert nested["wrapped"] is True
    assert nested["afterRemove"] == {
        "rows": 1,
        "names": ["f.roles.12345.settings.__n", "f.roles.12345.settings.0.value"],
        "count": "1",
        "outerRows": 1,
    }
    assert nested["afterAdd"] == {
        "rows": 2,
        "names": [
            "f.roles.12345.settings.__n",
            "f.roles.12345.settings.0.value",
            "f.roles.12345.settings.1.value",
        ],
        "count": "2",
        "values": [["f.roles.12345.settings.0.value=b"], ["f.roles.12345.settings.1.value="]],
    }


@pytest.mark.asyncio
async def test_a_seq_of_maps_can_be_emptied_through_the_page(patched):
    """The server half of gap 3: posting ``__n = 0`` with no rows writes ``rows: []``."""
    config_dir = patched(SEQ_FIXTURE, SEQ_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        csrf, revision = _csrf_and_revision(page)
        form = _posted_form(page)
        for key in [k for k in form if k.startswith("f.rows.") and not k.endswith(".__n")]:
            del form[key]
        form["f.rows.__n"] = "0"
        form["_csrf_token"] = csrf
        form["_revision"] = revision
        await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
        landed = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == "rows: []\n"
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_RESTART


def _regex_field(config_dir):
    tree = configgen.describe(configgen.load_schema(config_dir / "schemas" / "s.yaml"))
    field = next(f for f in configgen.flatten(tree) if f.kind == configgen.KIND_REGEX)
    return tree, field


def test_regex_value_excludes_a_fixed_key_beside_the_regex(tmp_path):
    """``enabled`` is a real key the mapping covers — never listed as a "custom entry"."""
    config_dir = _config_dir(tmp_path, SIBLING_FIXTURE, SIBLING_SCHEMA)
    tree, field = _regex_field(config_dir)
    value = configgen.regex_value(tree, field, configgen.read_document(config_dir / "main.yaml"))
    assert sorted(value) == ["greet"]


def test_regex_value_excludes_default_for_a_top_level_regex(tmp_path):
    """A top-level ``regex;(.+)`` reports the instance keys — NOT ``DEFAULT`` (nor the whole document)."""
    config_dir = _config_dir(tmp_path, TOPREGEX_FIXTURE, TOPREGEX_SCHEMA)
    tree, field = _regex_field(config_dir)
    value = configgen.regex_value(tree, field, configgen.read_document(config_dir / "main.yaml"))
    assert sorted(value) == ["inst1"]


@pytest.mark.asyncio
async def test_a_top_level_regex_instance_edit_lands(patched):
    """The ``()`` path case round-trips: the instance key is the field's FIRST token, not an empty one."""
    config_dir = patched(TOPREGEX_FIXTURE, TOPREGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        landed = await _open_and_post(client, page, {"f.inst1.n": "9"})
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == "DEFAULT:\n  n: 1\ninst1:\n  n: 9\n"
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVED_RESTART


@pytest.mark.asyncio
async def test_the_layout_chooser_renders_prefilled_and_a_no_op_save_keeps_the_file(patched):
    """The chooser's editors read each option's value the same way — through item access, not a method."""
    config_dir = patched(CHOICE_FIXTURE, CHOICE_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        await _open_and_post(client, page)
    assert 'value="x"' in page
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == CHOICE_FIXTURE


def test_the_template_reads_a_rows_values_with_item_access():
    """A static pin: ``row.values`` would resolve to the ``dict.values`` METHOD, not the row's mapping.

    The control macros live in the shared partial ``_config_fields.html`` (the ONE renderer the
    Settings page and a node's settings page both import), so that is where the pin reads them.

    """
    template = (REPO_ROOT / "services" / "webservice" / "templates" /
                "_config_fields.html").read_text(encoding="utf-8")
    assert "row['values'].get(rel)" in template
    assert "row.values.get(" not in template
    assert "entry['values'].get(rel)" in template
    assert "option['values'].get(rel)" in template


def test_the_page_reads_a_containers_value_from_the_document():
    """The fix's own line, pinned statically: the container value comes from the document, not ``values``."""
    source = (REPO_ROOT / "services" / "webservice" / "pages" /
              "settings.py").read_text(encoding="utf-8")
    assert "configgen.value_at(document, field.path)" in source
    assert "configgen.regex_value(tree, field, document)" in source


def test_the_regex_container_posts_the_entries_it_rendered():
    """A static pin: the regex container ships the ``__entries`` companion the save reads removals from.

    Read from the shared control partial (``_config_fields.html``), where the regex macro now lives.
    """
    template = (REPO_ROOT / "services" / "webservice" / "templates" /
                "_config_fields.html").read_text(encoding="utf-8")
    assert "__entries" in template
    assert "map(attribute='enc_key')" in template


def test_the_duplicate_entry_refusal_string_is_shipped_in_every_catalog():
    """The new refusal string is i18n-marked and filled in the four translated catalogs (never fuzzy)."""
    from babel.messages import pofile

    for language in ("cn", "de", "es", "ru"):
        with open(REPO_ROOT / "locale" / language / "LC_MESSAGES" / "webui.po",
                  encoding="utf-8") as handle:
            catalog = pofile.read_po(handle)
        by_id = {message.id: message for message in catalog if message.id}
        text = settings_page.SAVE_REFUSED_DUPLICATE_ENTRY
        assert text in by_id, f"'{text}' is missing from the {language} catalog"
        assert not by_id[text].fuzzy, f"'{text}' is fuzzy in {language}"
        assert by_id[text].string, f"'{text}' is left untranslated in {language}"


TWO_ENTRIES_FIXTURE = "commands:\n  a:\n    name: hi\n  b:\n    name: yo\n"


def test_a_forged_entries_list_naming_a_literal_sibling_deletes_nothing(tmp_path):
    """Gate 1a: a posted ``__entries`` naming a key the mapping covers by NAME must not delete it.

    ``enabled`` is a literal sibling of the regex; the render path never lists it as a custom entry,
    but the DELETE path took the posted list at face value. A forged post naming it must delete nothing.
    """
    config_dir = _config_dir(tmp_path, SIBLING_FIXTURE, SIBLING_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.__entries", "enabled"), ("f.greet.__key", "greet"), ("f.greet.name", "hi")])
    configgen.apply_form(document, form, _tree_of(config_dir))
    assert document.get("enabled") is True, "a forged entry list deleted a literal sibling"
    assert document["greet"]["name"] == "hi", "the real entry was disturbed"


def test_a_forged_entries_list_naming_default_deletes_nothing(tmp_path):
    """Gate 1b: a top-level regex forged to name ``DEFAULT`` must not delete the DEFAULT block."""
    config_dir = _config_dir(tmp_path, TOPREGEX_FIXTURE, TOPREGEX_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.__entries", "DEFAULT"), ("f.inst1.__key", "inst1"), ("f.inst1.n", "2")])
    configgen.apply_form(document, form, _tree_of(config_dir))
    assert document["DEFAULT"]["n"] == 1, "a forged entry list deleted DEFAULT"
    assert document["inst1"]["n"] == 2, "the instance was disturbed"


def test_a_legitimately_removed_entry_is_still_deleted(tmp_path):
    """Gate 1c (positive control): an operator entry with no survivor is STILL deleted."""
    config_dir = _config_dir(tmp_path, REGEX_FIXTURE, REGEX_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.commands.__entries", "greet%2Euser")])
    configgen.apply_form(document, form, _tree_of(config_dir))
    assert "greet.user" not in document["commands"], "the removed entry survived"


def test_one_of_two_entries_removed_leaves_the_survivor(tmp_path):
    """Gate 1d: two entries rendered, one removed — the survivor keeps its value, the other goes."""
    config_dir = _config_dir(tmp_path, TWO_ENTRIES_FIXTURE, REGEX_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.commands.__entries", "a\nb"), ("f.commands.b.__key", "b"),
                  ("f.commands.b.name", "yo")])
    configgen.apply_form(document, form, _tree_of(config_dir))
    assert "a" not in document["commands"], "the removed entry survived"
    assert document["commands"]["b"]["name"] == "yo", "the surviving entry lost its value"


NULLABLE_SEQ_SCHEMA = """\
type: map
nullable: false
mapping:
  rows:
    type: seq
    nullable: false
    sequence:
      - type: map
        nullable: false
        mapping:
          n: {type: int}
"""
NULLABLE_SEQ_FIXTURE = "rows:\n  - n: 3\n  - n: 4\n"


def test_a_forged_out_of_range_row_index_invents_no_rows(tmp_path):
    """Gate 2 (unit): the exact forged input must leave the document with its two real rows only.

    ``n`` is nullable, so the schema cannot refuse the junk rows — the server itself must refuse the
    forged index. The document is asserted unchanged, so no empty row was invented.
    """
    config_dir = _config_dir(tmp_path, NULLABLE_SEQ_FIXTURE, NULLABLE_SEQ_SCHEMA)
    document = configgen.read_document(config_dir / "main.yaml")
    form = _Form([("f.rows.__n", "6"), ("f.rows.5.n", "7")])
    with pytest.raises(configgen.UnknownFieldError):
        configgen.apply_form(document, form, _tree_of(config_dir))
    assert [row["n"] for row in document["rows"]] == [3, 4], "the forged index invented rows"


@pytest.mark.asyncio
async def test_a_forged_out_of_range_row_index_refuses_the_save(patched):
    """Gate 2 (end to end): the forged index is refused and the FILE keeps its two real rows."""
    config_dir = patched(NULLABLE_SEQ_FIXTURE, NULLABLE_SEQ_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        csrf, revision = _csrf_and_revision(page)
        form = _posted_form(page)
        form["f.rows.__n"] = "6"
        form["f.rows.5.n"] = "7"
        form["_csrf_token"] = csrf
        form["_revision"] = revision
        await client.post(settings_page.SETTINGS_SAVE_PATH, data=form)
        landed = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == NULLABLE_SEQ_FIXTURE, \
        "the forged out-of-range index invented rows on disk"
    banner = re.search('notice-msg">([^<]*)<', landed)
    assert html.unescape(banner.group(1)) == settings_page.SAVE_REFUSED_UNPLACEABLE


# ===================================== a keyed entry whose value is a seq of scalars (anticheat exemptions)

ANTICHEAT_YAML = """\
DEFAULT:
  detectors:
    allowed_weapons:
      exemptions:
        Su-27:
          - weapons.missiles.PL_12
        Su-33:
          - weapons.missiles.PL_12
"""

ANTICHEAT_PATH = "DEFAULT.detectors.allowed_weapons.exemptions"


@pytest.fixture
def anticheat_dir(scope_dir):
    """The scoped plugin page's temp config dir, with an anticheat exemptions block on disk."""
    (scope_dir / "plugins" / "anticheat.yaml").write_text(ANTICHEAT_YAML, encoding="utf-8")
    return scope_dir


def _posted_pairs(page: str) -> list[tuple[str, str]]:
    """Every ``f.`` field a browser WOULD post, as ordered pairs (repeated names preserved)."""
    page = _without_templates(page)
    out = []
    for tag in re.findall(r"<(?:input|textarea)\b[^>]*>", page):
        name = re.search(r'name="([^"]*)"', tag)
        if not name or not name.group(1).startswith("f."):
            continue
        value = re.search(r'value="([^"]*)"', tag)
        out.append((name.group(1), html.unescape(value.group(1)) if value else ""))
    return out


async def _post_pairs(client, page: str, pairs: list[tuple[str, str]],
                     route: str = "/actions/settings/config/plugin/anticheat"):
    csrf, revision = _csrf_and_revision(page)
    payload = pairs + [("_csrf_token", csrf), ("_revision", revision)]
    return await client.post(
        route,
        content=urllib.parse.urlencode(payload),
        headers={"content-type": "application/x-www-form-urlencoded"})


def _banner(landed: str) -> str:
    match = re.search('notice-msg">([^<]*)<', landed)
    return html.unescape(match.group(1))


@pytest.mark.asyncio
async def test_an_exemptions_entry_renders_its_list_rows(anticheat_dir, node_data):  # noqa: F811
    """Each aircraft entry's weapon list is a row-list control bound to the entry's concrete path."""
    app = _app(anticheat_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
    pairs = _posted_pairs(page)
    assert (f"f.{ANTICHEAT_PATH}.Su-27", "weapons.missiles.PL_12") in pairs
    assert (f"f.{ANTICHEAT_PATH}.Su-33", "weapons.missiles.PL_12") in pairs
    assert f'data-cfg-list="{ANTICHEAT_PATH}.Su-27"' in page
    # the new-entry template carries the placeholder the shipped script renames on a typed key
    assert f'name="f.{ANTICHEAT_PATH}.__KEY__"' in page


@pytest.mark.asyncio
async def test_unchanged_save_of_exemptions_is_byte_identical(anticheat_dir, node_data):  # noqa: F811
    app = _app(anticheat_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
        await _post_pairs(client, page, _posted_pairs(page))
        landed = (await client.get("/settings/plugin/anticheat")).text
    assert (anticheat_dir / "plugins" / "anticheat.yaml").read_text(encoding="utf-8") == ANTICHEAT_YAML
    assert _banner(landed) == settings_page.SAVED_NO_CHANGE


@pytest.mark.asyncio
async def test_editing_an_exemptions_list_row_writes_the_new_list(anticheat_dir, node_data):  # noqa: F811
    app = _app(anticheat_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
        target = f"f.{ANTICHEAT_PATH}.Su-27"
        pairs = [(name, value) for name, value in _posted_pairs(page) if name != target]
        pairs += [(target, "weapons.missiles.PL_12_EDIT"), (target, "weapons.missiles.R_27")]
        await _post_pairs(client, page, pairs)
        landed = (await client.get("/settings/plugin/anticheat")).text
    assert (anticheat_dir / "plugins" / "anticheat.yaml").read_text(encoding="utf-8") == (
        "DEFAULT:\n"
        "  detectors:\n"
        "    allowed_weapons:\n"
        "      exemptions:\n"
        "        Su-27:\n"
        "          - weapons.missiles.PL_12_EDIT\n"
        "          - weapons.missiles.R_27\n"
        "        Su-33:\n"
        "          - weapons.missiles.PL_12\n")
    assert _banner(landed) == settings_page.SAVED_RESTART


@pytest.mark.asyncio
async def test_a_new_exemptions_entry_with_values_is_written(anticheat_dir, node_data):  # noqa: F811
    app = _app(anticheat_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
        pairs = _posted_pairs(page)
        pairs += [(f"f.{ANTICHEAT_PATH}.__key", "F-16"),
                  (f"f.{ANTICHEAT_PATH}.F-16", "weapons.missiles.AIM_9")]
        await _post_pairs(client, page, pairs)
        landed = (await client.get("/settings/plugin/anticheat")).text
    assert (anticheat_dir / "plugins" / "anticheat.yaml").read_text(encoding="utf-8") == (
        ANTICHEAT_YAML.rstrip("\n") + "\n        F-16:\n          - weapons.missiles.AIM_9\n")
    assert _banner(landed) == settings_page.SAVED_RESTART


BOT_ROLES_YAML = """\
roles:
  Admin:
    - specialk
  DCS Admin:
    - mod1
  DCS:
    - member1
  Custom Squad:
    - Alpha
    - Bravo
"""


@pytest.mark.asyncio
async def test_bot_roles_custom_entry_renders_and_saves_its_list(scope_dir, node_data):  # noqa: F811
    """The same regex -> seq-of-text shape on the bot schema's ``roles`` mapping."""
    (scope_dir / "services" / "bot.yaml").write_text(BOT_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/service/bot")).text
        pairs = _posted_pairs(page)
        assert ("f.roles.Custom Squad", "Alpha") in pairs
        assert ("f.roles.Custom Squad", "Bravo") in pairs
        target = "f.roles.Custom Squad"
        pairs = [(name, value) for name, value in pairs if name != target]
        pairs += [(target, "Alpha"), (target, "Charlie")]
        csrf, revision = _csrf_and_revision(page)
        pairs += [("_csrf_token", csrf), ("_revision", revision)]
        response = await client.post(
            "/actions/settings/config/service/bot",
            content=urllib.parse.urlencode(pairs),
            headers={"content-type": "application/x-www-form-urlencoded"})
    assert response.status_code == 303
    after = (scope_dir / "services" / "bot.yaml").read_text(encoding="utf-8")
    assert "Custom Squad:\n    - Alpha\n    - Charlie\n" in after
    assert "Admin:\n    - specialk\n" in after


# ============================ a keyed entry whose value is a nested map / keyed map

DISCORD_SCHEMA_PATH = REPO_ROOT / "plugins" / "discord" / "schemas" / "discord_schema.yaml"
SRS_SCHEMA_PATH = REPO_ROOT / "plugins" / "srs" / "schemas" / "srs_schema.yaml"

DISCORD_ROLES_YAML = """\
DEFAULT:
  roles:
    '12345':
      on_add:
        message: welcome
"""

SRS_FREQS_YAML = """\
DEFAULT:
  atc_frequencies:
    blue:
      Airbase:
        - 30000FM
"""


def _assert_valid(path: Path, schema_path: Path) -> None:
    """The saved file accepted by the bot's OWN validator (the same set of schema files)."""
    from core.utils import validators
    validators.validate(str(path), configgen.schema_files_for(str(schema_path)),
                        raise_exception=True)


def _plugin_pairs_without(pairs, prefix: str):
    return [(name, value) for name, value in pairs if not name.startswith(prefix)]


@pytest.mark.asyncio
async def test_a_nested_regex_entry_renders_its_entries_and_template_seeding(scope_dir, node_data):  # noqa: F811
    (scope_dir / "plugins" / "discord.yaml").write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
    pairs = _posted_pairs(page)
    assert ("f.DEFAULT.roles.12345.on_add.message", "welcome") in pairs
    assert ("f.DEFAULT.roles.12345.on_add.__key", "on_add") in pairs
    # the nested container on the row, and the seeded template at each level
    assert 'data-cfg-regex="DEFAULT.roles"' in page
    assert 'data-cfg-regex="DEFAULT.roles.12345"' in page
    assert 'name="f.DEFAULT.roles.12345.__KEY__.message"' in page
    assert 'name="f.DEFAULT.roles.__KEY__.__KEY__1__.message"' in page


@pytest.mark.asyncio
async def test_an_unchanged_save_of_nested_roles_is_byte_identical(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "discord.yaml"
    path.write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
        await _post_pairs(client, page, _posted_pairs(page),
                          route="/actions/settings/config/plugin/discord")
        landed = (await client.get("/settings/plugin/discord")).text
    assert path.read_text(encoding="utf-8") == DISCORD_ROLES_YAML
    assert _banner(landed) == settings_page.SAVED_NO_CHANGE
    _assert_valid(path, DISCORD_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_editing_a_nested_roles_leaf_writes_it_at_the_concrete_path(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "discord.yaml"
    path.write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
        target = "f.DEFAULT.roles.12345.on_add.message"
        pairs = [(name, value) for name, value in _posted_pairs(page) if name != target]
        pairs.append((target, "edited"))
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/discord")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"roles": {"12345": {"on_add": {"message": "edited"}}}}}
    _assert_valid(path, DISCORD_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_adding_a_nested_roles_entry_writes_exactly_that_key(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "discord.yaml"
    path.write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
        pairs = _posted_pairs(page) + [
            ("f.DEFAULT.roles.12345.__key", "on_leave"),
            ("f.DEFAULT.roles.12345.on_leave.message", "bye"),
        ]
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/discord")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"roles": {"12345": {
            "on_add": {"message": "welcome"},
            "on_leave": {"message": "bye"},
        }}}}
    _assert_valid(path, DISCORD_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_removing_a_nested_roles_entry_deletes_exactly_that_key(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "discord.yaml"
    path.write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
        pairs = _plugin_pairs_without(_posted_pairs(page),
                                      "f.DEFAULT.roles.12345.on_add.")
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/discord")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"roles": {"12345": {}}}}
    _assert_valid(path, DISCORD_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_adding_and_removing_an_outer_roles_entry(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "discord.yaml"
    path.write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
        pairs = _posted_pairs(page) + [
            ("f.DEFAULT.roles.__key", "22222"),
            ("f.DEFAULT.roles.22222.__entries", ""),
            ("f.DEFAULT.roles.22222.__key", "on_remove"),
            ("f.DEFAULT.roles.22222.on_remove.message", "bye"),
        ]
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/discord")
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
            "DEFAULT": {"roles": {
                "12345": {"on_add": {"message": "welcome"}},
                "22222": {"on_remove": {"message": "bye"}},
            }}}
        _assert_valid(path, DISCORD_SCHEMA_PATH)

        page = (await client.get("/settings/plugin/discord")).text
        pairs = _plugin_pairs_without(_posted_pairs(page), "f.DEFAULT.roles.12345.")
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/discord")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"roles": {"22222": {"on_remove": {"message": "bye"}}}}}
    _assert_valid(path, DISCORD_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_srs_atc_frequencies_renders_the_nested_or_list_control(scope_dir, node_data):  # noqa: F811
    (scope_dir / "plugins" / "srs.yaml").write_text(SRS_FREQS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/srs")).text
    pairs = _posted_pairs(page)
    assert ("f.DEFAULT.atc_frequencies.blue.Airbase", "30000FM") in pairs
    assert ("f.DEFAULT.atc_frequencies.blue.Airbase.__form", "list") in pairs
    assert 'data-cfg-orlist="DEFAULT.atc_frequencies.blue.Airbase"' in page
    assert 'data-cfg-regex="DEFAULT.atc_frequencies.blue"' in page
    assert 'data-cfg-regex="DEFAULT.atc_frequencies"' in page


@pytest.mark.asyncio
async def test_an_unchanged_save_of_srs_atc_frequencies_is_byte_identical(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "srs.yaml"
    path.write_text(SRS_FREQS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/srs")).text
        await _post_pairs(client, page, _posted_pairs(page),
                          route="/actions/settings/config/plugin/srs")
        landed = (await client.get("/settings/plugin/srs")).text
    assert path.read_text(encoding="utf-8") == SRS_FREQS_YAML
    assert _banner(landed) == settings_page.SAVED_NO_CHANGE
    _assert_valid(path, SRS_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_editing_a_nested_srs_frequency_writes_it(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "srs.yaml"
    path.write_text(SRS_FREQS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/srs")).text
        target = "f.DEFAULT.atc_frequencies.blue.Airbase"
        pairs = [(name, value) for name, value in _posted_pairs(page) if name != target]
        pairs.append((target, "30000AM"))
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/srs")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"atc_frequencies": {"blue": {"Airbase": ["30000AM"]}}}}
    _assert_valid(path, SRS_SCHEMA_PATH)


@pytest.mark.asyncio
async def test_adding_and_removing_a_nested_srs_frequency_entry(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "srs.yaml"
    path.write_text(SRS_FREQS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/srs")).text
        pairs = _posted_pairs(page) + [
            ("f.DEFAULT.atc_frequencies.blue.__key", "Carrier"),
            ("f.DEFAULT.atc_frequencies.blue.Carrier.__form", "list"),
            ("f.DEFAULT.atc_frequencies.blue.Carrier", "251000AM"),
        ]
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/srs")
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
            "DEFAULT": {"atc_frequencies": {"blue": {
                "Airbase": ["30000FM"],
                "Carrier": ["251000AM"],
            }}}}
        _assert_valid(path, SRS_SCHEMA_PATH)

        page = (await client.get("/settings/plugin/srs")).text
        pairs = _plugin_pairs_without(_posted_pairs(page),
                                      "f.DEFAULT.atc_frequencies.blue.Airbase")
        await _post_pairs(client, page, pairs, route="/actions/settings/config/plugin/srs")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "DEFAULT": {"atc_frequencies": {"blue": {"Carrier": ["251000AM"]}}}}
    _assert_valid(path, SRS_SCHEMA_PATH)


def test_mizedit_terrains_section_entry_carries_its_nested_settings_choice():
    """Schema-level check for the fixed-alternative container's nested content (mizedit terrains)."""
    from services.webservice import scopes
    schema, _node_partial, instance_partial = scopes.extension_schema_parts("MizEdit")
    fields = scopes._frame_fields(schema, instance_partial)
    tree = configgen.Field(key="", kind=configgen.KIND_MAP, path=(), children=tuple(fields),
                           kind_label=configgen.KIND_LABELS[configgen.KIND_MAP])
    terrains = next(field for field in configgen.flatten(tree)
                    if field.kind == configgen.KIND_REGEX and field.alternatives)
    document = {"DEFAULT": {"terrains": {"Caucasus": {"settings": ["Winter"]}}}}
    entries = configgen.custom_entries(
        terrains, configgen.regex_value(tree, terrains, document), document=document)
    assert [entry["key"] for entry in entries] == ["Caucasus"]
    concrete = entries[0]["element"]
    settings = next(child for child in concrete.children if child.key == "settings")
    assert settings.kind == configgen.KIND_CHOICE
    assert "DEFAULT.terrains.Caucasus.settings" in entries[0]["maps"]["choices"]


FIXED_NESTED_SCHEMA = """\
type: map
nullable: false
mapping:
  DEFAULT:
    type: map
    nullable: false
    mapping:
      terrains:
        type: map
        nullable: false
        mapping:
          regex;(Caucasus|Syria):
            type: map
            nullable: false
            mapping:
              settings:
                type: map
                nullable: false
                mapping:
                  mode: {type: str, nullable: false}
"""

FIXED_NESTED_FIXTURE = "DEFAULT:\n  terrains:\n    Caucasus:\n      settings:\n        mode: winter\n"


ANTICHEAT_NUMBERS_YAML = """\
DEFAULT:
  enabled: true
  samples_per_second: 5
  flush_seconds: 1
  ammo_sample_seconds: 2.0
  retention_days: 30
"""


def _input_tag(page: str, name: str) -> str:
    match = re.search(r'<input\b[^>]*name="' + re.escape(name) + r'"[^>]*>', page)
    assert match, f"no input named {name}"
    return match.group(0)


@pytest.mark.asyncio
async def test_a_float_number_field_carries_step_any_and_an_int_field_steps_by_one(scope_dir, node_data):  # noqa: F811
    """The rendered controls: a float field accepts decimals, an int field keeps integer stepping."""
    (scope_dir / "plugins" / "anticheat.yaml").write_text(ANTICHEAT_NUMBERS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
    ammo = _input_tag(page, "f.DEFAULT.ammo_sample_seconds")
    assert 'type="number"' in ammo
    assert 'step="any"' in ammo
    assert 'min="0.5"' in ammo and 'max="30"' in ammo
    flush = _input_tag(page, "f.DEFAULT.flush_seconds")
    assert 'type="number"' in flush
    assert 'step="1"' in flush
    assert 'min="1"' in flush and 'max="10"' in flush


@pytest.mark.asyncio
async def test_posting_a_float_value_saves_it_as_a_float(scope_dir, node_data):  # noqa: F811
    path = scope_dir / "plugins" / "anticheat.yaml"
    path.write_text(ANTICHEAT_NUMBERS_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
        target = "f.DEFAULT.ammo_sample_seconds"
        pairs = [(name, value) for name, value in _posted_pairs(page) if name != target]
        pairs.append((target, "2.0"))
        await _post_pairs(client, page, pairs)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document["DEFAULT"]["ammo_sample_seconds"] == 2.0
    assert isinstance(document["DEFAULT"]["ammo_sample_seconds"], float)
    _assert_valid(path, REPO_ROOT / "plugins" / "anticheat" / "schemas" / "anticheat_schema.yaml")


@pytest.mark.asyncio
async def test_a_fixed_alternative_section_renders_its_nested_content(patched):
    config_dir = patched(FIXED_NESTED_FIXTURE, FIXED_NESTED_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
        assert 'data-cfg-regex="DEFAULT.terrains" data-cfg-sections' in page
        assert 'name="f.DEFAULT.terrains.Caucasus.settings.mode" value="winter"' in page
        await _open_and_post(client, page)
    assert (config_dir / "main.yaml").read_text(encoding="utf-8") == FIXED_NESTED_FIXTURE


# ======================================== keyed entry layout: the .cfg-vals wrapper and value caption

class _MarkupNode:
    __slots__ = ("tag", "attrs", "children", "parent")

    def __init__(self, tag, attrs, parent=None):
        self.tag = tag
        self.attrs = attrs
        self.children = []
        self.parent = parent

    def classes(self):
        return (self.attrs.get("class") or "").split()

    def text(self):
        return "".join(child if isinstance(child, str) else child.text() for child in self.children)


class _MarkupTree(HTMLParser):
    _VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input",
                       "link", "meta", "param", "source", "track", "wbr"})

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = _MarkupNode("#document", {})
        self.stack = [self.root]

    def _add(self, tag, attrs, push):
        node = _MarkupNode(tag, dict(attrs), self.stack[-1])
        self.stack[-1].children.append(node)
        if push and tag not in self._VOID:
            self.stack.append(node)

    def handle_starttag(self, tag, attrs):
        self._add(tag, attrs, True)

    def handle_startendtag(self, tag, attrs):
        self._add(tag, attrs, False)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def _markup_tree(page: str) -> _MarkupNode:
    parser = _MarkupTree()
    parser.feed(page)
    parser.close()
    return parser.root


def _walk(node):
    for child in node.children:
        if isinstance(child, _MarkupNode):
            yield child
            yield from _walk(child)


def _element_children(node):
    return [child for child in node.children if isinstance(child, _MarkupNode)]


def _keyed_rowboxes(root):
    return [node for node in _walk(root)
            if isinstance(node, _MarkupNode)
            and "data-cfg-row" in node.attrs
            and any("cfg-vals" in child.classes() for child in _element_children(node))]


def _enclosing_cfg_vals(node):
    parent = node.parent
    while parent is not None:
        if "cfg-vals" in parent.classes():
            return parent
        parent = parent.parent
    return None


def _assert_keyed_row_layout(rowbox):
    children = _element_children(rowbox)
    vals = [child for child in children if "cfg-vals" in child.classes()]
    assert len(vals) == 1, f"expected one .cfg-vals wrapper, got {len(vals)}"
    caption = next((child for child in _element_children(vals[0]) if child.tag == "span"), None)
    assert caption is not None, "the .cfg-vals wrapper has no value caption"
    assert {"cfg-subkey", "mono"} <= set(caption.classes())
    assert caption.text().strip() == "value"
    assert not any(child.tag in ("input", "textarea", "select") for child in children), \
        "a value editor is a direct child of the entry row instead of inside .cfg-vals"
    remove = [child for child in children
              if child.tag == "button" and "cfg-x" in child.classes() and "data-cfg-remove" in child.attrs]
    assert len(remove) == 1, "the entry row has no direct remove control"
    assert remove[0].attrs.get("aria-label") == "Remove entry"
    assert remove[0].attrs.get("title") == "Remove entry"
    return vals[0]


def _assert_value_editor_wrapped(root, name: str):
    matches = [node for node in _walk(root)
               if isinstance(node, _MarkupNode) and node.tag == "input"
               and node.attrs.get("name") == name]
    assert matches, f"the value editor {name!r} was not rendered"
    vals = _enclosing_cfg_vals(matches[0])
    assert vals is not None, f"the value editor {name!r} is not inside .cfg-vals"
    assert vals.parent is not None and "data-cfg-row" in vals.parent.attrs
    assert "cfg-rowbox" in vals.parent.classes()


@pytest.mark.asyncio
async def test_an_exemptions_entry_wraps_its_value_editor_in_cfg_vals(anticheat_dir, node_data):  # noqa: F811
    app = _app(anticheat_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/anticheat")).text
    root = _markup_tree(page)
    rowboxes = _keyed_rowboxes(root)
    assert rowboxes, "no keyed entry row carries the .cfg-vals wrapper"
    for rowbox in rowboxes:
        _assert_keyed_row_layout(rowbox)
    _assert_value_editor_wrapped(root, f"f.{ANTICHEAT_PATH}.Su-27")


@pytest.mark.asyncio
async def test_discord_roles_entries_wrap_their_value_editors(scope_dir, node_data):  # noqa: F811
    (scope_dir / "plugins" / "discord.yaml").write_text(DISCORD_ROLES_YAML, encoding="utf-8")
    app = _app(scope_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get("/settings/plugin/discord")).text
    root = _markup_tree(page)
    rowboxes = _keyed_rowboxes(root)
    assert len(rowboxes) >= 3, "the nested role entries and their templates must carry the wrapper"
    for rowbox in rowboxes:
        _assert_keyed_row_layout(rowbox)
    _assert_value_editor_wrapped(root, "f.DEFAULT.roles.12345.on_add.message")


@pytest.mark.asyncio
async def test_the_ordinary_settings_form_regex_rows_carry_the_value_wrapper(patched):
    config_dir = patched(REGEX_FIXTURE, REGEX_SCHEMA)
    app = _app(config_dir)
    async with asgi_client(app) as client:
        await _login(client, "staff")
        page = (await client.get(settings_page.SETTINGS_MAIN_PATH)).text
    root = _markup_tree(page)
    rowboxes = _keyed_rowboxes(root)
    assert len(rowboxes) >= 2, "the rendered entry and the template row must carry the wrapper"
    for rowbox in rowboxes:
        _assert_keyed_row_layout(rowbox)
    _assert_value_editor_wrapped(root, "f.commands.greet%2Euser.name")


def test_the_value_caption_and_remove_entry_strings_are_in_every_catalog():
    from babel.messages import pofile

    for language in ("cn", "de", "es", "fr", "it", "pl", "pt", "ru", "tr"):
        with open(REPO_ROOT / "locale" / language / "LC_MESSAGES" / "webui.po",
                  encoding="utf-8") as handle:
            catalog = pofile.read_po(handle)
        by_id = {message.id: message for message in catalog if message.id}
        for text in ("value", "Remove entry"):
            assert text in by_id, f"{text!r} is missing from the {language} catalog"
            assert not by_id[text].fuzzy, f"{text!r} is fuzzy in {language}"
            assert by_id[text].string, f"{text!r} is left untranslated in {language}"
