"""Synchronise welding telemetry with separate geometry messages."""


class GeometrySynchronizer:
    def __init__(self, max_buffer_size=500):
        self.telemetry_buffer = {}
        self.geometry_buffer = {}
        self.max_buffer_size = max_buffer_size
        self.last_processed_seq = -1

    def add_telemetry(self, payload):
        return self._add(payload, self.telemetry_buffer, self.geometry_buffer)

    def add_geometry(self, payload):
        return self._add(payload, self.geometry_buffer, self.telemetry_buffer)

    def _add(self, payload, own_buffer, other_buffer):
        if not isinstance(payload, dict):
            return None

        seq = payload.get("seq")
        timestamp = payload.get("timestamp")

        if not isinstance(seq, int) or not isinstance(timestamp, str):
            return None

        if seq <= self.last_processed_seq:
            return None

        own_buffer[seq] = payload

        # Wait until the matching message arrives from the other stream.
        if seq not in other_buffer:
            self._trim_buffers()
            return None

        other_payload = other_buffer.pop(seq)
        own_payload = own_buffer.pop(seq)

        # Never combine messages with different timestamps.
        if own_payload.get("timestamp") != other_payload.get("timestamp"):
            return None

        # Identify which message contains the geometry values.
        if "gap_width_mm" in own_payload:
            geometry = own_payload
            telemetry = other_payload
        else:
            geometry = other_payload
            telemetry = own_payload

        if "gap_width_mm" not in geometry:
            return None

        if "tracking_error_mm" not in geometry:
            return None

        merged = dict(telemetry)
        merged["gap_width_mm"] = geometry["gap_width_mm"]
        merged["tracking_error_mm"] = geometry["tracking_error_mm"]
        merged["geometry_source"] = geometry.get("source", "unknown")

        self.last_processed_seq = seq
        return merged

    def _trim_buffers(self):
        # Keep memory bounded if one stream stops arriving.
        for buffer in (self.telemetry_buffer, self.geometry_buffer):
            while len(buffer) > self.max_buffer_size:
                oldest_seq = min(buffer)
                del buffer[oldest_seq]
