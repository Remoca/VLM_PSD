"""Load JPEGs onto the workers and check their received order and contents."""

def select_views(cluster, images, folder):
    slots = ((0,), (1,), (2,), (3,)) if cluster.view_count == 4 else ((0,), (1,), (2,3), (4,))
    assert len(images) == cluster.view_count
    for rank, positions in zip(cluster.ranks, slots):
        views = [images[i] for i in positions]
        jpeg = [(folder / v["name"]).read_bytes() for v in views]
        result,_ = cluster.call(rank, {"op":"set_views","sizes":[len(x) for x in jpeg]}, b"".join(jpeg))
        assert result["sha256"] == [v["sha256"] for v in views]
