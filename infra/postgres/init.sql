-- Only the image's bootstrap user reads the temporary secret.
DO $bootstrap$
BEGIN
    EXECUTE format(
        'CREATE ROLE contextcompiler_app LOGIN PASSWORD %L',
        pg_read_file('/run/secrets/app_password')
    );
END
$bootstrap$;

REVOKE ALL ON DATABASE contextcompiler FROM PUBLIC;
GRANT CONNECT ON DATABASE contextcompiler TO contextcompiler_app;
GRANT USAGE, CREATE ON SCHEMA public TO contextcompiler_app;
