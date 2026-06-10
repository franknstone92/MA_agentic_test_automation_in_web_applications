# Evaluation Systems Setup

This document describes the systems used in our web testing experiments and how to set them up.

## PetClinic (Spring Boot)

We use the PetClinic web application as a test target for our experiments.

### Docker Setup

Pull the Docker image:

```bash
docker pull jbrisbin/spring-petclinic
```

Run the container (with a name for easier management):

```bash
docker run -d --name PetClinic -p 8080:8080 jbrisbin/spring-petclinic
```

We restart the container by name (`docker restart PetClinic`), so the name is important.


## OWASP Juice Shop

[GitHub](https://github.com/OWASP/www-project-juice-shop)

```bash
docker pull bkimminich/juice-shop
docker run -d --name juice-shop -p 3000:3000 bkimminich/juice-shop
```

## Bugzilla

```
https://ftp.mozilla.org/pub/webtools/bugzilla/developer-preview/bugzilla-5.9.1.tar.gz
```

```bash
docker compose up
```

Change the `CONTAINER_NAME` in `systems.py`.`BugZilla`.


## WordPress

```bash
docker run -d --name wp-db -e MYSQL_ROOT_PASSWORD=rootpassword -e MYSQL_DATABASE=wordpress -e MYSQL_USER=wordpress -e MYSQL_PASSWORD=wordpress mysql:5.7
```

```bash
docker run -d --name wordpress -p 8000:80 --link wp-db:mysql -e WORDPRESS_DB_HOST=wp-db:3306 -e WORDPRESS_DB_USER=wordpress -e WORDPRESS_DB_PASSWORD=wordpress -e WORDPRESS_DB_NAME=wordpress wordpress:latest
```