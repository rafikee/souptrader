"""Read-only access to a brokerage account through SnapTrade.

SnapTrade is the go-between for Schwab, which has no usable API of its own for
one person's account. The key is a SnapTrade Personal key, so it stands for the
person who made it and no user id goes with any request. The Schwab connection
itself was made as `read`, so nothing here could place an order even if it
tried; only the two listing calls below are ever used.
"""

PAGE = 1000


class SnapTradeError(RuntimeError):
    pass


class SnapTradeAccount:
    def __init__(self, client_id, consumer_key, account_id):
        if not client_id or not consumer_key or not account_id:
            raise SnapTradeError("SNAPTRADE_CLIENT_ID, SNAPTRADE_CONSUMER_KEY and "
                                 "SNAPTRADE_SCHWAB_ACCOUNT_ID must all be set")
        # Imported here so the dashboard and the tests never load the SDK.
        from snaptrade_client import SnapTrade, SnapTradeAuth
        self._api = SnapTrade(auth=SnapTradeAuth.personal_api_key(
            client_id=client_id, consumer_key=consumer_key))
        self._account_id = account_id

    def transactions(self):
        """Every transaction SnapTrade has for the account."""
        result, offset = [], 0
        while True:
            body = self._api.account_information.get_account_transactions(
                account_id=self._account_id, offset=offset, limit=PAGE).body
            page = body["data"]
            result.extend(page)
            offset += len(page)
            if not page or offset >= body["pagination"]["total"]:
                return result

    def disabled_connections(self):
        """Names of brokerages whose connection has stopped working.

        A broker's permission runs out every so often and SnapTrade then marks
        the connection disabled. It keeps answering with the data it already
        has, so without this check the sync would quietly stop finding anything new.
        """
        connections = self._api.connections.list_brokerage_authorizations().body
        return [(c.get("brokerage") or {}).get("name") or "a brokerage"
                for c in connections if c.get("disabled")]
