#!/bin/bash
docker build --build-arg UID=$(id -u) --build-arg MYUSER=$(whoami) -f hanabi-bot/Dockerfile -t hanabi-bot .
