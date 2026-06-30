FROM postgres:12

COPY third_party/hanabi-live/install/database_schema.sql /docker-entrypoint-initdb.d/init.sql

ENV POSTGRES_USER hanabiuser
ENV POSTGRES_DB hanabi
