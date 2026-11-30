import json
import os
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import parse_qs, urlsplit

from bot import Bot


class Handler(BaseHTTPRequestHandler):
    def send_body(self, status, content, kind):
        data = content.encode()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, value):
        self.send_body(status, json.dumps(value, ensure_ascii=False), "application/json")

    def do_POST(self):
        if self.path != "/ask":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 8192:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            question = data.get("question") if isinstance(data, dict) else None
            response = self.ask(question)
        except (UnicodeDecodeError, ValueError):
            return self.send_json(400, {"error": "Некорректный запрос"})
        except (OSError, KeyError):
            return self.send_json(503, {"error": "Модель недоступна"})
        self.send_json(200, response)

    def ask(self, question):
        if not isinstance(question, str) or not question.strip() or len(question) > 1500:
            raise ValueError("Некорректная длина вопроса")
        return self.server.bot.answer(question.strip())

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path != "/":
            return self.send_error(404)
        question = parse_qs(url.query).get("question", [""])[0]
        result = ""
        status = 200
        if question:
            try:
                response = self.ask(question)
                result = "<h2>Ответ</h2><p>" + escape(response["answer"]) + "</p>"
                if source := response["source"]:
                    result += ("<h2>Основание</h2><blockquote>" + escape(response["quote"])
                               + "</blockquote><code>" + escape(source["chunk_id"]) + "</code>")
            except ValueError:
                result = "<p>Некорректный запрос</p>"
                status = 400
            except (OSError, KeyError):
                result = "<p>Модель недоступна</p>"
                status = 503
        template = Path(__file__).with_name("form.html").read_text()
        body = Template(template).substitute(question=escape(question, quote=True), result=result)
        self.send_body(status, body, "text/html")


if __name__ == "__main__":
    with ThreadingHTTPServer((os.getenv("BIND_HOST", "127.0.0.1"), 8077), Handler) as server:
        server.bot = Bot()
        server.serve_forever()
