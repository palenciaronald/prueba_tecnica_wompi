# Infraestructura (no desplegada)

`cloudformation.yaml` define un bucket S3 privado (cifrado, versionado, sin acceso público), el proveedor y el rol OIDC de GitHub
limitado a la rama `main` del repositorio (solo `s3:PutObject` sobre `models/*` y `config/*`) y una alerta de presupuesto mensual.

**No se ha creado ningún recurso.** Requiere aprobación explícita del autor.

## Pasos (tras la aprobación)
1. Crear el stack con los parámetros `GitHubOwner`, `GitHubRepo`, `BucketName`, `AlertEmail` (y `CreateOidcProvider=false` si la cuenta ya tiene el proveedor).
2. En GitHub, definir las variables del repositorio (no secretos): `AWS_ROLE_ARN` (salida `RoleArn`), `S3_BUCKET` y, si hace falta, `AWS_REGION`.
3. Al hacer push a `main`, `.github/workflows/deploy.yml` corre pruebas y sube `models/` y `config/` a `s3://<bucket>/{models,config}/<versión>/`.

Si las variables no existen, la publicación se omite sin fallar.

## Alcance
La integración continua (`ci.yml`) corre en GitHub. La plantilla y el paso de publicación a AWS de `deploy.yml` son un diseño que no
se ha ejecutado contra una cuenta.
