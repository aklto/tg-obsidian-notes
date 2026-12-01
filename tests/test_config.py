from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from tgobsidian.config import Config, ConfigError, load_config

BASE = {
    "TG_BOT_TOKEN": "123:abc",
    "ALLOWED_CHAT_IDS": "123456789",
    "VAULT_PATH": "/tmp/vault",
    "DB_PATH": "/tmp/state.db",
}


def test_loads_minimal_env():
    cfg = load_config(BASE)
    assert isinstance(cfg, Config)
    assert cfg.tg_token == "123:abc"
    assert cfg.allowed_chat_ids == frozenset({123456789})
    assert cfg.openai_api_key is None
    assert cfg.max_links_per_note == 5
    assert cfg.git_author_name == "tg-obsidian-bot"
    assert cfg.asr_model == "gpt-transcribe"


def test_parses_multiple_chat_ids_ignoring_spaces():
    cfg = load_config(BASE | {"ALLOWED_CHAT_IDS": " 1 , 2,3 "})
    assert cfg.allowed_chat_ids == frozenset({1, 2, 3})


def test_missing_token_is_an_error():
    env = {k: v for k, v in BASE.items() if k != "TG_BOT_TOKEN"}
    with pytest.raises(ConfigError, match="TG_BOT_TOKEN"):
        load_config(env)


def test_empty_whitelist_is_an_error():
    with pytest.raises(ConfigError, match="ALLOWED_CHAT_IDS"):
        load_config(BASE | {"ALLOWED_CHAT_IDS": ""})


def test_non_numeric_chat_id_is_an_error():
    with pytest.raises(ConfigError, match="ALLOWED_CHAT_IDS"):
        load_config(BASE | {"ALLOWED_CHAT_IDS": "1,abc"})


def test_config_is_frozen():
    cfg = load_config(BASE)
    with pytest.raises(FrozenInstanceError):
        cfg.tg_token = "other"  # type: ignore[misc]


def test_chat_ids_of_only_separators_is_an_error():
    with pytest.raises(ConfigError, match="ALLOWED_CHAT_IDS"):
        load_config(BASE | {"ALLOWED_CHAT_IDS": " , "})


def test_api_key_is_stripped_when_present():
    cfg = load_config(BASE | {"OPENAI_API_KEY": "  sk-test  "})
    assert cfg.openai_api_key == "sk-test"


def test_blank_api_key_becomes_none():
    cfg = load_config(BASE | {"OPENAI_API_KEY": "   "})
    assert cfg.openai_api_key is None


def test_audio_dir_defaults_next_to_the_database():
    cfg = load_config(BASE)
    assert cfg.audio_dir is None
    assert cfg.audio_path == Path("/tmp/audio")


def test_audio_dir_is_taken_from_the_environment():
    cfg = load_config(BASE | {"AUDIO_DIR": "/srv/voice"})
    assert cfg.audio_path == Path("/srv/voice")


def test_blank_audio_dir_falls_back_to_the_default():
    cfg = load_config(BASE | {"AUDIO_DIR": "   "})
    assert cfg.audio_path == Path("/tmp/audio")


def test_audio_dir_inside_the_vault_is_an_error():
    with pytest.raises(ConfigError, match="vault"):
        load_config(BASE | {"AUDIO_DIR": "/tmp/vault/assets"})


def test_audio_dir_equal_to_the_vault_is_an_error():
    with pytest.raises(ConfigError, match="vault"):
        load_config(BASE | {"AUDIO_DIR": "/tmp/vault"})


def test_default_audio_dir_inside_the_vault_is_an_error():
    with pytest.raises(ConfigError, match="vault"):
        load_config(BASE | {"DB_PATH": "/tmp/vault/state/state.db"})


def test_vault_name_defaults_to_the_clone_directory_name():
    cfg = load_config(BASE)
    assert cfg.vault_name is None
    assert cfg.obsidian_vault_name == "vault"


def test_vault_name_is_taken_from_the_environment():
    cfg = load_config(BASE | {"VAULT_NAME": "Мой vault"})
    assert cfg.obsidian_vault_name == "Мой vault"


def test_paths_are_path_objects():
    cfg = load_config(BASE)
    assert cfg.vault_path == Path("/tmp/vault")
    assert cfg.db_path == Path("/tmp/state.db")


@pytest.mark.parametrize("missing", ["VAULT_PATH", "DB_PATH", "ALLOWED_CHAT_IDS"])
def test_each_required_key_is_checked(missing: str):
    env = {k: v for k, v in BASE.items() if k != missing}
    with pytest.raises(ConfigError, match=missing):
        load_config(env)


def test_llm_defaults_are_applied():
    cfg = load_config(BASE)
    assert cfg.llm_model == "gpt-6-luna"
    assert cfg.llm_timeout_s == 15.0


def test_llm_model_can_be_overridden():
    assert load_config(BASE | {"LLM_MODEL": "другая"}).llm_model == "другая"


def test_blank_llm_model_falls_back_to_default():
    assert load_config(BASE | {"LLM_MODEL": "   "}).llm_model == "gpt-6-luna"


def test_timeout_can_be_overridden():
    assert load_config(BASE | {"LLM_TIMEOUT_S": "7.5"}).llm_timeout_s == 7.5


def test_non_numeric_timeout_is_refused():
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        load_config(BASE | {"LLM_TIMEOUT_S": "скоро"})


def test_non_positive_timeout_is_refused():
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        load_config(BASE | {"LLM_TIMEOUT_S": "0"})


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_timeout_is_refused(value: str):
    """float("nan") <= 0 — это False, поэтому без isfinite nan прошёл бы проверку."""
    with pytest.raises(ConfigError, match="LLM_TIMEOUT_S"):
        load_config(BASE | {"LLM_TIMEOUT_S": value})


def test_max_links_can_be_overridden():
    assert load_config(BASE | {"MAX_LINKS_PER_NOTE": "3"}).max_links_per_note == 3


def test_negative_max_links_is_refused():
    with pytest.raises(ConfigError, match="MAX_LINKS_PER_NOTE"):
        load_config(BASE | {"MAX_LINKS_PER_NOTE": "-1"})


def test_non_numeric_max_links_is_refused():
    with pytest.raises(ConfigError, match="MAX_LINKS_PER_NOTE"):
        load_config(BASE | {"MAX_LINKS_PER_NOTE": "пять"})
