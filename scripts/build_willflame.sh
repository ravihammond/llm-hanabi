#!/bin/bash
docker build --build-arg UID=$(id -u) --build-arg MYUSER=$(whoami) -f docker/willflame.Dockerfile -t hanabi-bot .
