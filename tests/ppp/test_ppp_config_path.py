"""sbatch/ppp/ppp_config_path.py: bare config names -> TOML paths under setup01/configs/."""
import pytest


@pytest.fixture
def cp(load_script, tmp_path, monkeypatch):
    """The resolver pointed at a tmp setup dir; cwd is a scratch dir with no configs."""
    module = load_script("sbatch/ppp/ppp_config_path.py")
    setup = tmp_path / "setup01"
    configs = setup / "configs"
    for rel in ("base/default.toml", "vi/vi_th_0_3.toml", "presets/dup.toml", "exp/dup.toml",
                "archive/old.toml", "presets/archive/nested.toml"):
        (configs / rel).parent.mkdir(parents=True, exist_ok=True)
        (configs / rel).write_text("")
    (setup / "legacy_flat.toml").write_text("")
    monkeypatch.setattr(module, "SETUP_DIR", str(setup))
    monkeypatch.setattr(module, "CONFIG_DIR", str(configs))
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    module.configs = configs  # convenience for the tests
    return module


def test_unique_bare_name(cp):
    assert cp.resolve_path("default.toml") == str(cp.configs / "base" / "default.toml")


def test_ambiguous_bare_name(cp):
    with pytest.raises(cp.ConfigNotFound, match="ambiguous"):
        cp.resolve_path("dup.toml")


def test_subfolder_path_disambiguates(cp):
    assert cp.resolve_path("exp/dup.toml") == str(cp.configs / "exp" / "dup.toml")


def test_top_level_archive_is_skipped(cp):
    with pytest.raises(cp.ConfigNotFound):
        cp.resolve_path("old.toml")
    # Only configs/archive/ is excluded; an archive/ deeper down is searched.
    assert cp.resolve_path("nested.toml") == str(cp.configs / "presets" / "archive" / "nested.toml")


def test_legacy_flat_file(cp):
    assert cp.resolve_path("legacy_flat.toml").endswith("setup01/legacy_flat.toml")


def test_cwd_relative_path_wins(cp, tmp_path):
    local = tmp_path / "cwd" / "vi"
    local.mkdir()
    (local / "vi_th_0_3.toml").write_text("")
    assert cp.resolve_path("vi/vi_th_0_3.toml") == "vi/vi_th_0_3.toml"


def test_absolute_paths(cp):
    path = str(cp.configs / "base" / "default.toml")
    assert cp.resolve_path(path) == path
    with pytest.raises(cp.ConfigNotFound):
        cp.resolve_path(str(cp.configs / "missing.toml"))


def test_missing_name(cp):
    with pytest.raises(cp.ConfigNotFound, match="not found"):
        cp.resolve_path("nope.toml")


def test_cli_exit_code(cp, capsys):
    assert cp.main(["ppp_config_path.py", "default.toml"]) == 0
    assert capsys.readouterr().out.strip().endswith("base/default.toml")
    assert cp.main(["ppp_config_path.py", "default.toml", "nope.toml"]) == 1
