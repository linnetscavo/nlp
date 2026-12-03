# Лабораторная № 6. Java-клиент для локальной LLM

vLLM запускает Qwen2.5-0.5B-Instruct на CPU и предоставляет OpenAI-совместимый API на `127.0.0.1:8000`. Консольный клиент на Java с LangChain4j предоставляет модели инструмент `fetchURL`. По запросу модели Java скачивает страницу и передаёт ей HTML. Если по ссылке доступен бинарный файл, Java передаёт текстовое сообщение с указанием выбрать HTML-страницу.

## Требования

- Компьютер с x86-64 CPU и Docker с поддержкой Linux-контейнеров. На Windows подходит Docker Desktop.
- Docker Compose v2, JDK 17 или новее, Maven и curl.
- Интернет для скачивания образа, весов модели и Java-зависимостей при первом запуске. Обработка запросов к модели выполняется локально.

Выполняйте команды из этой папки.

## 1. Запуск vLLM

```sh
docker compose up -d
docker compose logs -f vllm
```

После строки `Application startup complete` нажмите Ctrl+C, чтобы выйти из просмотра логов. Контейнер продолжит работать.

## 2. Проверка API

В PowerShell используйте `curl.exe` вместо `curl`.

```sh
curl -sS --fail-with-body -H "Content-Type: application/json" --data-binary "@smoke-chat.json" http://127.0.0.1:8000/v1/chat/completions
curl -sS --fail-with-body -H "Content-Type: application/json" --data-binary "@smoke-tool.json" http://127.0.0.1:8000/v1/chat/completions
```

Первый ответ содержит `2 + 2 equals 4.` в поле `choices[0].message.content`. Во втором ответе в `choices[0].message.tool_calls` появится запрос на вызов `fetchURL` с адресом `https://example.com/`.

## 3. Демонстрация клиента

Чтобы прогнать сразу три сценария и завершить клиент, передайте ему вопросы из `demo.txt`. Команда для PowerShell выглядит так.

```powershell
Get-Content .\demo.txt | mvn -q compile exec:java
```

Для Bash используйте `mvn -q compile exec:java < demo.txt`. В каждом сценарии видно вопрос, сообщения между Java и vLLM, итоговый ответ и время от получения вопроса до ответа. Для скачивания HTML и PDF нужен интернет.

Чтобы вводить вопросы вручную, запустите чат.

```sh
mvn compile exec:java
```

Если в терминале Windows кириллица превращается в знаки вопроса, перед запуском выполните `chcp 1251` в той же вкладке.

Введите по одной строке.

```text
Use fetchURL to open https://example.com/ and tell me the page title.
Use fetchURL to open https://www.rfc-editor.org/rfc/rfc9110.pdf and tell me what the tool returns.
What is 2 + 2?
/exit
```

- Для HTML вывод показывает вызов `fetchURL`, статус `HTTP 200`, тип `text/html` и фрагмент HTML. По нему модель определяет заголовок **Example Domain**.
- Для PDF вывод показывает `application/pdf` и текст, который Java передаёт модели с просьбой выбрать HTML-страницу. В строке `[Java -> user]` клиент выводит тип файла из HTTP-ответа.
- На вопрос без ссылки клиент отправляет обычный запрос к модели.

В вопросе с URL клиент требует вызов инструмента на первом шаге. Имя инструмента и аргумент формирует модель. После получения результата клиент отключает вызовы инструментов для итогового ответа. Инструмент принимает публичные HTTP(S)-адреса из текущего вопроса и передаёт модели до 4096 байт текста страницы.

После проверки остановите контейнер.

```sh
docker compose stop vllm
```

## Файлы проекта

- `compose.yaml` — локальный сервер модели.
- `pom.xml` — сборка Java-клиента и версии зависимостей.
- `src/Main.java` — консольный чат и настройка LangChain4j.
- `src/UrlTool.java` — инструмент загрузки страницы.
- `smoke-chat.json` и `smoke-tool.json` — запросы для проверки API через curl.
- `demo.txt` — три вопроса для демонстрации Java-клиента.
