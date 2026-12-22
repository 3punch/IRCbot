.PHONY: help install run web test lint format format-check check docker-up docker-down

help:
	@echo "دستورات موجود:"
	@echo "  make install       نصب وابستگی‌ها (اجرا + توسعه)"
	@echo "  make run           اجرای ربات تلگرام"
	@echo "  make web           اجرای داشبورد وب (چت مرورگری)"
	@echo "  make test          اجرای تست‌های پروژه"
	@echo "  make lint          بررسی کیفیت کد با ruff"
	@echo "  make format        فرمت‌سازی خودکار کد"
	@echo "  make format-check  بررسی فرمت بدون تغییر فایل‌ها"
	@echo "  make check         اجرای lint + format-check + تست"
	@echo "  make docker-up     اجرای کانتینرهای داکر (بات + اولاما)"
	@echo "  make docker-down   توقف کانتینرهای داکر"

install:
	pip install -r requirements.txt
	pip install -e ".[dev]"

run:
	python bot.py

web:
	python web_bot.py

test:
	pytest tests/ -q

lint:
	ruff check .

format:
	ruff format .

format-check:
	ruff format --check .

check: lint format-check test

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
