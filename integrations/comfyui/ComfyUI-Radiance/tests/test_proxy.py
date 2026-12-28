import sys, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radiance_client import proxy_fetch, proxy_target


class TestProxyTarget(unittest.TestCase):
    def test_models_path(self):
        self.assertEqual(proxy_target("models", "http://127.0.0.1:8084"),
                         "http://127.0.0.1:8084/v1/models")

    def test_https_accepted(self):
        self.assertEqual(proxy_target("models", "https://radiance.example:8000"),
                         "https://radiance.example:8000/v1/models")

    def test_trailing_slashes_stripped(self):
        self.assertEqual(proxy_target("models", "http://host:8000///"),
                         "http://host:8000/v1/models")

    def test_loras_path_names_the_model(self):
        self.assertEqual(proxy_target("loras", "http://host:8000/", "qwen-image"),
                         "http://host:8000/v1/loras?model=qwen-image")

    def test_loras_model_is_url_encoded(self):
        self.assertEqual(proxy_target("loras", "http://host:8000", "a b/c&d=e?"),
                         "http://host:8000/v1/loras?model=a%20b%2Fc%26d%3De%3F")

    def test_loras_without_model_raises(self):
        for model in (None, "", "   "):
            with self.assertRaises(ValueError):
                proxy_target("loras", "http://host:8000", model)

    def test_bad_scheme_raises(self):
        for url in ("ftp://host:8000", "file:///etc/passwd", "host:8000", "javascript:alert(1)",
                    "//host:8000"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_query_or_fragment_raises(self):
        # appended after a query or fragment, /v1/models would leave the path
        for url in ("http://host:8000/?x=", "http://host:8000#a", "http://host:8000/?"):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_empty_url_raises(self):
        for url in ("", "   ", None, "http://", "https:///"):
            with self.assertRaises(ValueError, msg=repr(url)):
                proxy_target("models", url)

    def test_unknown_kind_raises(self):
        for kind in ("", "chat", "videos", "../models"):
            with self.assertRaises(ValueError, msg=kind):
                proxy_target(kind, "http://host:8000", "m")

    def test_userinfo_and_metadata_and_bad_port_refused(self):
        for url in (
            "http://user:pass@127.0.0.1:8000",
            "http://169.254.169.254/latest",
            "http://[fe80::1]:8000",
            "http://100.100.100.200:80",
            "http://metadata.google.internal",
            "http://127.0.0.1:notaport",
            "http://127.0.0.1:8000\r\nX-Inject: 1",
        ):
            with self.assertRaises(ValueError, msg=url):
                proxy_target("models", url)

    def test_allowlist_restricts_hosts(self):
        self.assertEqual(
            proxy_target("models", "http://127.0.0.1:8000", allowed_hosts=["127.0.0.1"]),
            "http://127.0.0.1:8000/v1/models",
        )
        with self.assertRaises(ValueError):
            proxy_target("models", "http://10.0.0.5:8000", allowed_hosts=["127.0.0.1"])

    def test_proxy_fetch_enforces_byte_cap(self):
        class BigHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_GET(self):
                body = b"x" * 2048
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = HTTPServer(("127.0.0.1", 0), BigHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/models"
            st, _ct, data = proxy_fetch(url, timeout=5.0, max_bytes=4096)
            self.assertEqual(st, 200)
            self.assertEqual(len(data), 2048)
            with self.assertRaises(ValueError):
                proxy_fetch(url, timeout=5.0, max_bytes=1024)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
