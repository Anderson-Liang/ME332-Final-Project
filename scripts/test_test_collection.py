"""Keep optional perception dependencies from hiding unrelated unit tests."""

import os
import configparser
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


PROJECT = Path(__file__).resolve().parents[1]


def test_optional_module_skip_preserves_other_interaction_tests(tmp_path):
    shutil.copy(PROJECT / 'src/me332_interaction/setup.cfg', tmp_path / 'setup.cfg')
    tests = tmp_path / 'test'
    tests.mkdir()
    (tests / 'test_a_optional.py').write_text(
        "import pytest\n"
        "pytest.importorskip('me332_intentionally_absent_dependency')\n"
        "def test_optional():\n    assert True\n"
    )
    (tests / 'test_b_required.py').write_text(
        "def test_required():\n    assert True\n"
    )
    environment = os.environ.copy()
    environment.pop('PYTEST_ADDOPTS', None)
    report = tmp_path / 'result.xml'
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', f'--junitxml={report}'],
        cwd=tmp_path, env=environment, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cases = ET.parse(report).findall('.//testcase')
    assert any(case.get('name') == 'test_required' for case in cases)
    assert len([case for case in cases if case.find('skipped') is not None]) == 1


def test_root_collection_excludes_generated_evidence_and_outputs(tmp_path):
    shutil.copy(PROJECT / 'pytest.ini', tmp_path / 'pytest.ini')
    configuration = configparser.ConfigParser()
    configuration.read(tmp_path / 'pytest.ini')
    for directory in configuration['pytest']['testpaths'].split():
        (tmp_path / directory).mkdir(parents=True)
    (tmp_path / 'src/me332_go2/test/test_required.py').write_text(
        "def test_required():\n    assert True\n"
    )
    for directory in ('evidence', 'outputs', '.local', 'build', 'install'):
        generated = tmp_path / directory
        generated.mkdir()
        (generated / 'test_generated.py').write_text(
            "raise RuntimeError('generated experiment must not be collected')\n"
        )
    environment = os.environ.copy()
    environment.pop('PYTEST_ADDOPTS', None)
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q'], cwd=tmp_path, env=environment,
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert '1 passed' in result.stdout


def test_root_collection_preserves_duplicate_names_and_optional_skips(tmp_path):
    shutil.copy(PROJECT / 'pytest.ini', tmp_path / 'pytest.ini')
    configuration = configparser.ConfigParser()
    configuration.read(tmp_path / 'pytest.ini')
    for directory in configuration['pytest']['testpaths'].split():
        (tmp_path / directory).mkdir(parents=True)
    for package in ('me332_go2', 'me332_nav'):
        (tmp_path / f'src/{package}/test/test_stairs.py').write_text(
            f'def test_{package}_stairs():\n    assert True\n'
        )
    (tmp_path / 'src/me332_interaction/test/test_a_optional.py').write_text(
        "import pytest\npytest.importorskip('me332_intentionally_absent_dependency')\n"
    )
    (tmp_path / 'src/me332_interaction/test/test_z_required.py').write_text(
        'def test_required_after_optional():\n    assert True\n'
    )
    environment = os.environ.copy()
    environment.pop('PYTEST_ADDOPTS', None)
    report = tmp_path / 'result.xml'
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', f'--junitxml={report}'], cwd=tmp_path,
        env=environment, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    cases = ET.parse(report).findall('.//testcase')
    passed = [case.get('name') for case in cases
              if case.find('skipped') is None and case.find('failure') is None]
    assert set(passed) == {'test_me332_go2_stairs', 'test_me332_nav_stairs', 'test_required_after_optional'}
    assert len([case for case in cases if case.find('skipped') is not None]) == 1
