#%% modules

import mock
import pytest
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from textwrap import dedent
from zipfile import Path as ZipPath, ZipFile

import phenopype as pp



#%% tests



def test_print_colours_without_pkg_resources():
    script = dedent("""
        import sys
        from pathlib import Path
        from unittest.mock import patch

        sys.modules["pkg_resources"] = None
        import phenopype
        import phenopype.utils as utils

        with patch("phenopype.utils.webbrowser.open_new_tab") as open_new_tab:
            phenopype.print_colours()

        open_new_tab.assert_called_once()
        (path,) = open_new_tab.call_args.args
        assert isinstance(path, str)
        expected = Path(utils.__file__).with_name("assets") / "wc3_colours.html"
        assert Path(path).resolve() == expected.resolve()
        assert Path(path).is_file()
        assert utils._RESOURCE_STACK is None
        assert utils._CACHED_COLOURS_PATH is None
        """)
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", script], check=True)


def test_print_colours_keeps_extracted_resource_until_exit(monkeypatch):
    html = b"<html>Colour palette</html>"
    with ZipFile(BytesIO(), "w") as archive:
        archive.writestr("assets/wc3_colours.html", html)
        monkeypatch.setattr(pp.utils, "files", lambda package: ZipPath(archive))
        monkeypatch.setattr(pp.utils, "_RESOURCE_STACK", None)
        monkeypatch.setattr(pp.utils, "_CACHED_COLOURS_PATH", None)
        as_file = mock.Mock(wraps=pp.utils.as_file)
        monkeypatch.setattr(pp.utils, "as_file", as_file)
        register = mock.Mock()
        monkeypatch.setattr(pp.utils, "atexit", mock.Mock(register=register))
        open_new_tab = mock.Mock(side_effect=[None, RuntimeError("browser failed"), None])
        monkeypatch.setattr(pp.utils.webbrowser, "open_new_tab", open_new_tab)

        try:
            pp.print_colours()

            (path,) = open_new_tab.call_args.args
            assert isinstance(path, str)
            extracted = Path(path)
            assert extracted.read_bytes() == html

            with pytest.raises(RuntimeError, match="browser failed"):
                pp.print_colours()
            pp.print_colours()

            assert open_new_tab.call_args_list == [mock.call(path)] * 3
            assert extracted.read_bytes() == html
            as_file.assert_called_once()
            register.assert_called_once_with(pp.utils._RESOURCE_STACK.close)
        finally:
            if pp.utils._RESOURCE_STACK is not None:
                pp.utils._RESOURCE_STACK.close()

    assert not extracted.exists()


def test_load_image(settings, project):
    
    project.add_files(
        image_dir=pytest.image_dir, 
        mode="link", 
        include="stickle"
        )
    
    image = pp.load_image(pytest.template_path_1)
    image = pp.load_image(project.dir_paths[0])    
    image = pp.load_image(project.root_dir)    
    image = pp.load_image("string")
    image = pp.load_image(2)
    
    image = pp.load_image(pytest.image_path, mode="colour")
    image = pp.load_image(pytest.image_path, mode="gray")
    image = pp.load_image(pytest.image_path)

    assert image.__class__.__name__ == "ndarray"

   
def test_save_image(image):

    pp.save_image(image, file_name="test.jpg", dir_path=pytest.test_dir)
    pp.save_image(image, file_name="test.jpg", dir_path=pytest.test_dir, overwrite=True)


    assert os.path.isfile(os.path.join(pytest.test_dir, "test.jpg"))
