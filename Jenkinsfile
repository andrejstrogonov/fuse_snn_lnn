pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
        timeout(time: 45, unit: 'MINUTES')
    }

    environment {
        PROJECT_NAME = 'fuse_snn_lnn'
        ENV_FILE = '.env.example'
        COMPOSE_FILE = 'docker-compose.yml'
        OPENAI_API_KEY = 'local'
        DMR_CHAT_MODEL = 'huggingface.co/unsloth/qwen3.6-35b-a3b-gguf:UD-IQ2_M'
        DMR_EMBEDDING_MODEL = 'huggingface.co/ggml-org/bge-m3-q8_0-gguf:Q8_0'
        EMBEDDING_DIM = '1024'
        HOST_PORT = '8090'
    }

    stages {
        stage('Validate Compose') {
            steps {
                dir('/workspace') {
                    sh 'docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" -p "$PROJECT_NAME" config --quiet'
                }
            }
        }

        stage('Rust tests') {
            steps {
                dir('/workspace') {
                    sh '''
                        docker build --target build -t ${PROJECT_NAME}:test .
                        docker run --rm --entrypoint bash ${PROJECT_NAME}:test -lc \
                          'cargo test --locked --bin fuse_snn_lnn'
                    '''
                }
            }
        }

        stage('Build application image') {
            steps {
                dir('/workspace') {
                    sh 'docker compose --env-file "$ENV_FILE" -f "$COMPOSE_FILE" -p "$PROJECT_NAME" build --progress=plain fuse-snn-lnn'
                }
            }
        }

    }

}
