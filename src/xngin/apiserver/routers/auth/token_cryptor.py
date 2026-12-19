import os
from pathlib import Path

from chafernet import Chafernet, Context, InvalidTokenError, Keyset

LOCAL_KEYSET_SENTINEL = "local"

# Number of seconds in the future that a token's timestamp may be.
MAX_CLOCK_SKEW = 5


def _read_local_keyset(local_keyset_filename: str) -> str:
    """Development environments may use a key in the local filesystem."""
    try:
        return Path(local_keyset_filename).read_text()
    except OSError as err:
        raise TokenCryptorMisconfiguredError(f"The {local_keyset_filename} file cannot be read.") from err


class TokenCryptorMisconfiguredError(Exception):
    pass


class TokenCryptor:
    """TokenCryptor wraps Chafernet using environment variables as the primary source of keys.

    These tokens allow passing opaque blobs of authenticated and encrypted data to the client. They can only be
    decoded by the server.
    """

    def __init__(self, ttl: int, keyset_env_var: str, local_keyset_filename: str, prefix: str):
        self._chafernet: Chafernet | None = None
        self._ttl = ttl
        self._keyset_env_var = keyset_env_var
        self._local_keyset_filename = local_keyset_filename
        self._prefix = prefix

    @property
    def _instance(self) -> Chafernet:
        if not self._chafernet:
            self._chafernet = Chafernet(self._new_keyset(), max_clock_skew=MAX_CLOCK_SKEW)
        return self._chafernet

    def _new_keyset(self) -> Keyset:
        keys = os.environ.get(self._keyset_env_var, "")
        if not keys:
            raise TokenCryptorMisconfiguredError(f"{self._keyset_env_var} is not set but is required.")
        if keys == LOCAL_KEYSET_SENTINEL:
            keys = _read_local_keyset(self._local_keyset_filename)
        try:
            return Keyset.from_base64(keys)
        except ValueError as err:
            raise TokenCryptorMisconfiguredError(f"{self._keyset_env_var} is invalid") from err

    def check_configured(self) -> None:
        """Raises TokenCryptorMisconfiguredError unless the keyset is present and valid."""
        self._new_keyset()

    def encrypt(self, plaintext: bytes | str, aad: bytes | Context) -> str:
        return self._prefix + self._instance.encrypt(plaintext, aad)

    def decrypt(self, token: str, aad: bytes | Context) -> bytes:
        if not token.startswith(self._prefix):
            raise InvalidTokenError("token is missing its prefix")
        return self._instance.decrypt(token[len(self._prefix) :], self._ttl, aad)
