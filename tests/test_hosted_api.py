import unittest
try:
    import flask
except ImportError:
    flask = None

@unittest.skipIf(flask is None, "Install requirements-hosted.txt for hosted API tests")
class HostedTests(unittest.TestCase):
    def setUp(self):
        from hosted_app import create_app
        class Fixture:
            docs = {"1":{"title":"Evidence"}}
            dev_claims = [{"id":1,"claim":"Sample scientific claim"}]
            def candidates(self,query,method,top_k):
                return [{"id":"1","title":"Evidence","section":"Abstract · sentences 1–1","text":"Exact evidence sentence.",
                         "retrieval_score":0.5,"query_term_coverage":0.5}]
        self.client = create_app(Fixture()).test_client()

    def test_public_routes(self):
        with self.client.get("/") as response:
            self.assertEqual(response.status_code,200)
        self.assertEqual(self.client.get("/api/health").json["corpus"],"SciFact 2020")
        self.assertEqual(len(self.client.get("/api/config").json["samples"]),1)
        for method in ("bm25","tfidf","dense","hybrid"):
            r=self.client.post("/api/search",json={"claim":"Scientific claim","method":method,"top_k":5})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.json["method_id"],method)
            self.assertEqual(r.json["candidates"][0]["text"],"Exact evidence sentence.")
            self.assertIn("does not verify",r.json["notice"])
            self.assertEqual(r.headers["Cache-Control"],"no-store")

    def test_validation(self):
        for payload in ({},{"claim":"the and"},{"claim":"test","method":[]},{"claim":"test","top_k":True},{"claim":"test","top_k":1000}):
            self.assertEqual(self.client.post("/api/search",json=payload).status_code,400)
        self.assertEqual(self.client.post("/api/search",data=b"x",content_type="text/plain").status_code,415)
        self.assertEqual(self.client.post("/api/search",data=b"x"*17000,content_type="application/json").status_code,413)
