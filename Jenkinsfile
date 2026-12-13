pipeline {
    agent { label 'docker && nvidia' }

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        OPENAI_API_KEY = 'local'
        DMR_CHAT_MODEL = 'ai/qwen2.5-coder'
        DMR_EMBEDDING_MODEL = 'ai/mxbai-embed-large'
        EMBEDDING_DIM = '1024'
        HOST_PORT = '8090'
    }

    stages {
        stage('Validate Compose') {
            steps {
                sh 'docker compose --env-file .env.example config --quiet'
            }
        }

        stage('Rust tests') {
            steps {
                sh '''
                    docker run --rm \
                      -v "$PWD:/src" \
                      -w /src \
                      rust:1.89 \
                      cargo test --locked --bin fuse_snn_lnn
                '''
            }
        }

        stage('Build image') {
            steps {
                sh 'docker compose --env-file .env.example build fuse-snn-lnn'
            }
        }

        stage('Deploy') {
            when { branch 'main' }
            steps {
                sh '''
                    docker compose up --pull always -d --build
                    for attempt in $(seq 1 60); do
                      if curl --fail --silent http://localhost:${HOST_PORT}/healthz; then
                        exit 0
                      fi
                      sleep 5
                    done
                    docker compose logs --tail=100 fuse-snn-lnn
                    exit 1
                '''
            }
        }
    }

    post {
        always {
            sh 'docker compose ps || true'
        }
    }
}
