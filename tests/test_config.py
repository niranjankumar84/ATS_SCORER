from pathlib import Path
import backend.core.config as config


def test_config_weights_sum_to_100():
    assert sum(config.SCORE_WEIGHTS.values()) == 100
    assert config.SCORE_WEIGHTS == {
        'formatting': 20,
        'keywords': 25,
        'content': 25,
        'skill_validation': 15,
        'ats_compatibility': 15,
    }


def test_config_no_stray_quotes_or_trailing_slashes():
    assert config.SPACY_MODEL_SECONDARY == 'en_core_web_sm'
    assert config.SPACY_MODEL_PRIMARY == 'en_core_web_md'
    for origin in config.ALLOWED_ORIGINS:
        assert not origin.endswith('/'), f"Origin should not end with '/': {origin}"
    assert 'http://localhost:8501' in config.ALLOWED_ORIGINS


def test_config_supabase_key_aliases():
    assert config.SUPABASE_KEY == config.SUPABASE_ANON_KEY
    assert config.SUPABASE_PUBLISHABLE_KEY == config.SUPABASE_ANON_KEY
    if config.SUPABASE_URL:
        assert 'pjaixvvmctdhixpuevrn.supabase.co' in config.SUPABASE_URL
        assert 'pjaj' not in config.SUPABASE_URL


def test_config_bert_model_path_exists():
    model_dir = Path(config.SENTENCE_TRANSFORMER_MODEL)
    assert model_dir.is_dir()
    assert (model_dir / 'model.safetensors').is_file()
    assert (model_dir / 'config.json').is_file()
    assert (model_dir / 'modules.json').is_file()


def test_validate_config_clean():
    issues = config.validate_config(strict=False)
    assert issues == []
