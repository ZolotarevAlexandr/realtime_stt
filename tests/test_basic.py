# A simple test to verify our imports and config load correctly
def test_config_loads():
    from src.config import Settings
    settings = Settings()
    assert settings.host == "127.0.0.1"
    assert settings.port == 8765
    assert settings.default_model == "whisper_turbo"
