#!/usr/bin/env bash
# OPTIONAL helper — download a YouTube playlist as mp3 on your laptop, then
# push the files into a Unity Catalog Volume.
#
# Why this runs locally, not on Databricks:
#   YouTube aggressively bot-blocks requests from datacenter IPs. A
#   residential-IP machine (your laptop) slides right through. So:
#   download here, then push the mp3s into the UC Volume.
#
# Usage (all variables required — there are no sensible defaults):
#   PLAYLIST_URL='https://www.youtube.com/playlist?list=...' \
#   CATALOG=main SCHEMA=audio_analytics VOLUME=audio SUBDIR=mydata \
#   PROFILE=DEFAULT \
#     ./scripts/ingest_youtube.sh
#
# Re-runnable: yt-dlp writes into archive.txt, so subsequent runs only pull
# videos that have been added to the playlist since last time.
#
# Requires: yt-dlp (brew install yt-dlp) and the Databricks CLI configured.

set -euo pipefail

: "${PLAYLIST_URL:?Set PLAYLIST_URL to a YouTube playlist URL}"
CATALOG="${CATALOG:-main}"
SCHEMA="${SCHEMA:-audio_analytics}"
VOLUME="${VOLUME:-audio}"
SUBDIR="${SUBDIR:-}"
PROFILE="${PROFILE:-DEFAULT}"

DEST="${DEST:-$HOME/Downloads/audio_analytics${SUBDIR:+/$SUBDIR}}"
if [ -n "$SUBDIR" ]; then
  VOLUME_PATH="dbfs:/Volumes/${CATALOG}/${SCHEMA}/${VOLUME}/raw/${SUBDIR}/"
else
  VOLUME_PATH="dbfs:/Volumes/${CATALOG}/${SCHEMA}/${VOLUME}/raw/"
fi

echo "Playlist:    $PLAYLIST_URL"
echo "Local dest:  $DEST"
echo "UC Volume:   $VOLUME_PATH"
echo "DB profile:  $PROFILE"

mkdir -p "$DEST"
cd "$DEST"

echo
echo "Step 1/2: downloading playlist with yt-dlp…"
# --audio-quality 5 ≈ 128 kbps VBR mp3; plenty for speech. Stable IDs as
# filenames (video_id.mp3) so downstream code can dedupe by name.
yt-dlp \
  -f bestaudio \
  --extract-audio \
  --audio-format mp3 \
  --audio-quality 5 \
  --no-warnings \
  --retries 3 \
  --fragment-retries 3 \
  --concurrent-fragments 4 \
  --download-archive archive.txt \
  -o "%(id)s.%(ext)s" \
  "$PLAYLIST_URL"

mp3_count=$(find . -maxdepth 1 -name "*.mp3" | wc -l | tr -d ' ')
total_mb=$(du -sm . | awk '{print $1}')
echo "  got $mp3_count mp3 file(s), ${total_mb} MB on disk"

echo
echo "Step 2/2: uploading to UC Volume…"
# `databricks fs cp --recursive` uploads the whole directory, but we only
# want mp3s (not archive.txt or download.log). Use a glob on the source.
for f in *.mp3; do
  [ -f "$f" ] || continue
  databricks fs cp --overwrite "$f" "${VOLUME_PATH}$f" --profile "$PROFILE"
done

echo
echo "Done. The Databricks pipeline can now be triggered:"
echo "  databricks bundle run audio_analytics_pipeline --profile $PROFILE"
