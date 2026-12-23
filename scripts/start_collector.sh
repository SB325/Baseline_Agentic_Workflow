source bedrock-session.sh

echo "    AWS_ACCESS_KEY_ID: ${AWS_ACCESS_KEY_ID:0:8}..."

MAIN_COMPOSE_PATH="$HOME/src/homeserver/"
cd $MAIN_COMPOSE_PATH

docker compose up -d bedrock-cost-collector --build