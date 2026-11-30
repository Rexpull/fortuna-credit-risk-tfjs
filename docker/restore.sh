#!/bin/sh
# Runs once, when the container starts with an empty data directory.
set -e
pg_restore --no-owner --no-privileges -U "$POSTGRES_USER" -d "$POSTGRES_DB" /data/fortuna_hackathon.dump
