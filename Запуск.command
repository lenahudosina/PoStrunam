#!/bin/bash
set -e
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.11/bin:$HOME/.local/bin:$PATH"
mkdir -p data
exec > >(tee -a data/launch.log) 2>&1
trap 'code=$?; if [ "$code" -ne 0 ]; then echo "Ошибка запуска ($code). Пришли файл data/launch.log."; read -r -p "Enter для выхода: " _ || true; fi' EXIT
if [ "$(uname -s)" != Darwin ]; then echo 'Этот файл запуска предназначен для macOS.'; exit 1; fi
if [ ! -x .venv/bin/python ]; then
  if command -v python3.11 >/dev/null 2>&1; then python3.11 -m venv .venv
  elif command -v uv >/dev/null 2>&1; then uv venv --python 3.11 .venv --seed
  else
    echo 'Нужен Python 3.11. Установи его один раз с официального сайта или установи uv.'
    open 'https://www.python.org/downloads/release/python-3119/'
    exit 1
  fi
fi
if [ ! -f .venv/.ready ] || [ requirements.txt -nt .venv/.ready ]; then
  echo 'Устанавливаем локальные модели и библиотеки. Нужен интернет и свободное место на диске.'
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m pip check
  .venv/bin/python -c 'import torch, torchaudio, lv_chordia, demucs, faster_whisper, soundfile, imageio_ffmpeg; print("Импорт библиотек: OK")'
  touch .venv/.ready
fi
if [ -f pdf_tab_ocr.swift ] && { [ ! -x .venv/bin/po-tab-ocr ] || [ pdf_tab_ocr.swift -nt .venv/bin/po-tab-ocr ]; } &&
   xcode-select -p >/dev/null 2>&1; then
  if ! xcrun swiftc -O pdf_tab_ocr.swift -o .venv/bin/po-tab-ocr; then
    echo 'Модуль чтения графических табов не собран.'
  fi
fi
# Keep the window open; Ctrl+C stops the local server.
.venv/bin/python server.py
