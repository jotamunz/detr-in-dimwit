package syntheticFloorplansDataset

import dataset.Batch
import dataset.DrawingDataset.Split
import dataset.PythonModules
import dataset.Sample
import dataset.drawingsOf
import dimwit.*
import dimwit.jax.Jax
import dimwit.python.PyBridge.liftPyTensor
import dimwit.tensor.Tensor4
import me.shadaj.scalapy.py
import me.shadaj.scalapy.py.SeqConverters

import scala.language.implicitConversions

/** Axis over the [[FloorplanClass]] values a node of a floor plan is classified into. */
trait FloorplanClasses derives Label

/** Axis over the [[FloorplanRelationship]] values a relationship of a floor plan is classified into. */
trait FloorplanRelationships derives Label

/** How a node of a floor plan is placed by its two points. */
enum Placement:

  /** Not at all: the node is its class alone. */
  case Nowhere

  /** As the ends of a horizontal or vertical segment, read rightwards or downwards. */
  case Segment

  /** As two corners of a box, its back-left and then its front-right, which also say which way it
    * faces.
    */
  case Box

/** What a node of a floor plan is: a wall, a door or a window, a room, or a piece of furniture.
  *
  * [[NoNode]] marks a position the record does not reach, which is also where a transcription of its
  * nodes stops.
  */
enum FloorplanClass(val id: Int, val recordName: String, val placement: Placement):

  case NoNode extends FloorplanClass(0, "", Placement.Nowhere)

  /** A wall with the outside on one side, from a corner or junction to the next. */
  case OutsideWall extends FloorplanClass(1, "outside wall", Placement.Segment)

  /** A wall with rooms on both sides, from a corner or junction to the next. */
  case InsideWall extends FloorplanClass(2, "inside wall", Placement.Segment)

  /** Placed by its jambs, in an inside wall. */
  case Door extends FloorplanClass(3, "door", Placement.Segment)

  /** Placed by its jambs, in an outside wall. */
  case OutsideDoor extends FloorplanClass(4, "outside door", Placement.Segment)

  /** Placed by its jambs, in an outside wall. */
  case Window extends FloorplanClass(5, "window", Placement.Segment)

  // A room is where the walls that border it say it is.
  case Living extends FloorplanClass(6, "living", Placement.Nowhere)
  case Kitchen extends FloorplanClass(7, "kitchen", Placement.Nowhere)
  case Bedroom extends FloorplanClass(8, "bedroom", Placement.Nowhere)
  case Bathroom extends FloorplanClass(9, "bathroom", Placement.Nowhere)
  case Storage extends FloorplanClass(10, "storage", Placement.Nowhere)
  case Balcony extends FloorplanClass(11, "balcony", Placement.Nowhere)

  case Bed extends FloorplanClass(12, "bed", Placement.Box)
  case Nightstand extends FloorplanClass(13, "nightstand", Placement.Box)
  case Wardrobe extends FloorplanClass(14, "wardrobe", Placement.Box)
  case Desk extends FloorplanClass(15, "desk", Placement.Box)
  case Sofa extends FloorplanClass(16, "sofa", Placement.Box)
  case Armchair extends FloorplanClass(17, "armchair", Placement.Box)
  case CoffeeTable extends FloorplanClass(18, "coffee table", Placement.Box)
  case Tv extends FloorplanClass(19, "tv", Placement.Box)
  case Shelves extends FloorplanClass(20, "shelves", Placement.Box)
  case Dining extends FloorplanClass(21, "dining", Placement.Box)
  case Bistro extends FloorplanClass(22, "bistro", Placement.Box)
  case Counter extends FloorplanClass(23, "counter", Placement.Box)
  case Sink extends FloorplanClass(24, "sink", Placement.Box)
  case Hob extends FloorplanClass(25, "hob", Placement.Box)
  case Fridge extends FloorplanClass(26, "fridge", Placement.Box)
  case Toilet extends FloorplanClass(27, "toilet", Placement.Box)
  case Basin extends FloorplanClass(28, "basin", Placement.Box)
  case Bathtub extends FloorplanClass(29, "bathtub", Placement.Box)
  case Shower extends FloorplanClass(30, "shower", Placement.Box)
  case Washer extends FloorplanClass(31, "washer", Placement.Box)
  case Plant extends FloorplanClass(32, "plant", Placement.Box)

  def isNode: Boolean = this != FloorplanClass.NoNode

  def isPlaced: Boolean = placement != Placement.Nowhere

object FloorplanClass:

  def fromId(id: Int): FloorplanClass =
    values.find(_.id == id).getOrElse(throw IllegalArgumentException(s"unknown floor plan class id: $id"))

  def indicator[V: IsFloating](vtype: VType[V])(holds: FloorplanClass => Boolean): Tensor1[FloorplanClasses, V] =
    Tensor1(Axis[FloorplanClasses], vtype).fromArray(values.map(nodeClass => if holds(nodeClass) then 1f else 0f))

/** What a relationship of a floor plan is.
  *
  * [[NoRelationship]] marks a position the record does not reach.
  */
enum FloorplanRelationship(val id: Int, val recordName: String, val isSymmetric: Boolean):

  case NoRelationship extends FloorplanRelationship(0, "", false)

  /** Two walls sharing an end, held once with the two it links in ascending order. */
  case Joined extends FloorplanRelationship(1, "joined", true)

  /** A door, outside door or window, and the wall it stands in. */
  case In extends FloorplanRelationship(2, "in", false)

  /** A wall, door, outside door or window, and a room on one side of it. */
  case Borders extends FloorplanRelationship(3, "borders", false)

  def isRelationship: Boolean = this != FloorplanRelationship.NoRelationship

object FloorplanRelationship:

  def fromId(id: Int): FloorplanRelationship =
    values.find(_.id == id).getOrElse(throw IllegalArgumentException(s"unknown floor plan relationship id: $id"))

  def indicator[V: IsFloating](vtype: VType[V])(holds: FloorplanRelationship => Boolean): Tensor1[FloorplanRelationships, V] =
    Tensor1(Axis[FloorplanRelationships], vtype).fromArray(values.map(relationship => if holds(relationship) then 1f else 0f))

/** The nodes of a floor plan, laid out along `Node`: each a class and its two points (see
  * [[Placement]]), as a fraction of the drawing's side. A node placed nowhere, and a position the
  * record does not reach, which holds [[FloorplanClass.NoNode]], has both points at 0.
  */
case class FloorplanNodes[Node](
    nodeClass: Tensor1[Node, Int32],
    startX: Tensor1[Node, Float32],
    startY: Tensor1[Node, Float32],
    endX: Tensor1[Node, Float32],
    endY: Tensor1[Node, Float32]
)

/** The relationships between those nodes, laid out along `Edge`, naming the nodes they relate by
  * their position along `Node`. The positions a record does not reach hold
  * [[FloorplanRelationship.NoRelationship]].
  */
case class FloorplanEdges[Edge](
    relationship: Tensor1[Edge, Int32],
    subject: Tensor1[Edge, Int32],
    obj: Tensor1[Edge, Int32]
):

  /** Every relationship's rank in `kindRank`, by what it is and the class of the node it starts
    * from, which is one of `nodeClass`.
    */
  def ranked[Node: Label](kindRank: Tensor2[FloorplanRelationships, FloorplanClasses, Float32], nodeClass: Tensor1[Node, Int32])(using Label[Edge]): Tensor1[Edge, Float32] =
    zipvmap(Axis[Edge])(relationship, nodeClass.slice(Axis[Node].at(subject))):
      case (related, startsFrom) => kindRank.slice(Axis[FloorplanRelationships].at(related)).slice(Axis[FloorplanClasses].at(startsFrom))

/** What a floor plan's drawing encodes: its nodes, and the relationships between them. */
case class FloorplanRecord[Node, Edge](nodes: FloorplanNodes[Node], edges: FloorplanEdges[Edge])

/** [[FloorplanRecord]] for a batch of floor plans along the axis `S`. A model that predicts no
  * relationships reads the nodes alone.
  */
case class FloorplanRecordBatch[S, Node, Edge](
    nodeClass: Tensor2[S, Node, Int32],
    startX: Tensor2[S, Node, Float32],
    startY: Tensor2[S, Node, Float32],
    endX: Tensor2[S, Node, Float32],
    endY: Tensor2[S, Node, Float32],
    relationship: Tensor2[S, Edge, Int32],
    subject: Tensor2[S, Edge, Int32],
    obj: Tensor2[S, Edge, Int32]
):

  /** The same records, laid out again in `nodeSlots` and `edgeSlots` positions: their nodes by the
    * rank of their class, their relationships by the rank of their kind (see
    * [[FloorplanEdges.ranked]]), lowest first, each in a fresh random order within a rank, and the
    * positions they do not reach last. Drawn on the device.
    *
    * @param classRank Ranks [[FloorplanClass.NoNode]] above every class, so that the positions a
    *                  record does not reach come last. Ranking every other class the same lays the
    *                  nodes out in any order.
    * @param kindRank Ranking every kind the same lays the relationships out in any order.
    */
  def permuted(
      key: Key,
      nodeSlots: AxisExtent[Node],
      edgeSlots: AxisExtent[Edge],
      classRank: Tensor1[FloorplanClasses, Float32] = FloorplanClass.indicator(VType[Float32])(!_.isNode),
      kindRank: Tensor2[FloorplanRelationships, FloorplanClasses, Float32] = FloorplanRecordBatch.anyKind
  )(using Label[S], Label[Node], Label[Edge]): FloorplanRecordBatch[S, Node, Edge] =
    val plans = nodeClass.shape.extent(Axis[S])
    val (heldNodes, heldEdges) = (nodeClass.shape(Axis[Node]), relationship.shape(Axis[Edge]))
    require(heldNodes <= nodeSlots.size, s"records of $heldNodes nodes do not fit in ${nodeSlots.size}")
    require(heldEdges <= edgeSlots.size, s"records of $heldEdges relationships do not fit in ${edgeSlots.size}")
    val (emptyNodes, emptyEdges) = (Axis[Node] -> (nodeSlots.size - heldNodes), Axis[Edge] -> (edgeSlots.size - heldEdges))
    def nowhere(placed: Tensor2[S, Node, Float32]) = concatenate(placed, Tensor(Shape(plans, emptyNodes), VType[Float32]).fill(0f), Axis[Node])
    def nothing(named: Tensor2[S, Edge, Int32]) = concatenate(named, Tensor(Shape(plans, emptyEdges), VType[Int32]).fill(0), Axis[Edge])
    val paddedClass = concatenate(nodeClass, Tensor(Shape(plans, emptyNodes), VType[Int32]).fill(FloorplanClass.NoNode.id), Axis[Node])
    val paddedRelationship = concatenate(relationship, Tensor(Shape(plans, emptyEdges), VType[Int32]).fill(FloorplanRelationship.NoRelationship.id), Axis[Edge])

    val (forNodes, forEdges) = key.split2()
    val (nodeKeys, edgeKeys) = (forNodes.splitToTensor(plans), forEdges.splitToTensor(plans))
    val (classes, startXs, startYs, endXs, endYs, nodeOrders) =
      zipvmap(Axis[S])(paddedClass, nowhere(startX), nowhere(startY), nowhere(endX), nowhere(endY), nodeKeys):
        case (nodeClass, startX, startY, endX, endY, key) =>
          val order = FloorplanRecordBatch.inOrder(classRank.slice(Axis[FloorplanClasses].at(nodeClass)), key.item)
          def reordered[V](placed: Tensor1[Node, V]) = placed.slice(Axis[Node].at(order))
          (reordered(nodeClass), reordered(startX), reordered(startY), reordered(endX), reordered(endY), order)
    val (relationships, subjects, objs) =
      zipvmap(Axis[S])(paddedRelationship, nothing(subject), nothing(obj), paddedClass, nodeOrders, edgeKeys):
        case (relationship, subject, obj, nodeClass, nodeOrder, key) =>
          val notThere = FloorplanRelationship.indicator(VType[Float32])(!_.isRelationship).slice(Axis[FloorplanRelationships].at(relationship))
          val kind = FloorplanEdges(relationship, subject, obj).ranked(kindRank, nodeClass)
          val order = FloorplanRecordBatch.inOrder(kind + notThere *! (kindRank.max + 1f), key.item)
          val related = relationship.slice(Axis[Edge].at(order))
          // A relationship names the nodes it relates by their position, and a node that sat at
          // `at` before sits at `renamed(at)` now.
          val renamed = nodeOrder.argsort(Axis[Node])
          def moved(named: Tensor1[Edge, Int32]) = renamed.slice(Axis[Node].at(named.slice(Axis[Edge].at(order))))
          val (movedSubject, movedObj) = (moved(subject), moved(obj))
          def is(holds: FloorplanRelationship => Boolean) =
            val marked = FloorplanRelationship.indicator(VType[Float32])(holds).slice(Axis[FloorplanRelationships].at(related))
            marked > Tensor.like(marked).fill(0f)
          // A symmetric relationship names the two it relates in ascending order, and a position
          // holding no relationship relates nothing.
          val none = Tensor.like(movedSubject).fill(0)
          (
            related,
            where(is(_.isRelationship), where(is(_.isSymmetric), minimum(movedSubject, movedObj), movedSubject), none),
            where(is(_.isRelationship), where(is(_.isSymmetric), maximum(movedSubject, movedObj), movedObj), none)
          )
    FloorplanRecordBatch(classes, startXs, startYs, endXs, endYs, relationships, subjects, objs)

object FloorplanRecordBatch:

  /** Every kind of relationship ranked the same. */
  def anyKind: Tensor2[FloorplanRelationships, FloorplanClasses, Float32] =
    Tensor(Shape2(Axis[FloorplanRelationships] -> FloorplanRelationship.values.size, Axis[FloorplanClasses] -> FloorplanClass.values.size), VType[Float32]).fill(0f)

  /** A batch of records laid out in order, along `batch`. */
  def of[S: Label, Node: Label, Edge: Label](records: Seq[FloorplanGraph], batch: Axis[S], nodes: AxisExtent[Node], edges: AxisExtent[Edge]): FloorplanRecordBatch[S, Node, Edge] =
    val laidOut = records.map(_.record(nodes, edges))
    def stacked[L: Label, V](read: FloorplanRecord[Node, Edge] => Tensor1[L, V]) = stack(laidOut.map(read), batch)
    FloorplanRecordBatch(
      stacked(_.nodes.nodeClass), stacked(_.nodes.startX), stacked(_.nodes.startY), stacked(_.nodes.endX), stacked(_.nodes.endY),
      stacked(_.edges.relationship), stacked(_.edges.subject), stacked(_.edges.obj)
    )

  /** The order that reads the positions by ascending `rank`, shuffled within a rank. */
  private def inOrder[L: Label](rank: Tensor1[L, Float32], key: Key): Tensor1[L, Int32] =
    val slots = rank.shape.extent(Axis[L])
    val shuffle = dimwit.Random.permutation(slots)(key).asFloat(VType[Float32])
    (rank *! slots.size.toFloat + shuffle).argsort(Axis[L])

/** A corpus of synthetic floor plans, and how much room a record of it needs: the most nodes and
  * relationships a record of any of its splits holds, which every slot is sized from.
  */
enum FloorplanCorpus(val name: String, val repoId: String, val storedSide: Int, val maxNodes: Int, val maxRelationships: Int):

  /** Walls, doors and windows, how the walls are joined and which wall every opening stands in. */
  case Plain extends FloorplanCorpus("synthetic-floorplans", "benikm91/synthetic-floorplans-for-transcription", 512, 73, 101)

  /** Plans of a newer generator, furnished so that every room shows its kind: besides the walls and
    * openings, the rooms, which walls and openings border each, and the furniture.
    */
  case Furnished extends FloorplanCorpus("synthetic-floorplans-furnished", "benikm91/synthetic-floorplans-with-furnitures-for-transcription", 256, 127, 207)

  /** Plans of the same generator as [[Plain]] under seeds of their own, which no model is trained on:
    * the plans a language model is aligned on.
    */
  case PlainLLava extends FloorplanCorpus("synthetic-floorplans-llava", "jotamunz/synthetic-floorplans", 512, 73, 101)

object FloorplanCorpus:

  /** The corpus a run names on its command line. */
  def named(name: String): FloorplanCorpus =
    values.find(_.name == name).getOrElse(sys.error(s"no floor plan corpus named '$name': ${values.map(_.name).mkString(", ")}"))

/** Axis of the floor plans of a part. */
private trait Plans derives Label

/** DimWit wrapper around a [[FloorplanCorpus]], backed by ScalaPy. Its files are downloaded on first
  * use and read from the Hugging Face cache after.
  *
  * Call `dimwit.initialize()` once before using this loader.
  *
  * {{{
  * dimwit.initialize()
  *
  * val data = SyntheticFloorplans.open(Axis[Width], Axis[Height], Axis[Channel], Axis[Node], Axis[Edge])(FloorplanCorpus.Plain, Split.Train, canvas = 128)
  * val batch = data.batches(Axis[Batch] -> 64, afterSteps = 0).next()
  * }}}
  */
object SyntheticFloorplans:

  /** Opens a split, its drawings read at `canvas` pixels a side: the corpus's stored side or a
    * divisor of it, every pixel then the mean of the block it covers. A part is averaged down the
    * first time it is read at a side, and kept beside the Hugging Face cache. A record's points are
    * fractions of the side, so they are the same at any `canvas`.
    *
    * A split is read in its parts of 50,000 plans, each read when it is reached, so that only one
    * part's records are held at a time; its drawings stay memory mapped.
    */
  def open[W: Label, H: Label, C: Label, Node: Label, Edge: Label](
      width: Axis[W],
      height: Axis[H],
      channel: Axis[C],
      node: Axis[Node],
      edge: Axis[Edge]
  )(corpus: FloorplanCorpus, split: Split, canvas: Int): SyntheticFloorplans[W, H, C, Node, Edge] =
    require(corpus.storedSide % canvas == 0, s"drawings of ${corpus.storedSide} pixels do not average down to $canvas")
    val parts = module.parts(corpus.repoId, split.fileName).as[Seq[py.Dynamic]].map: part =>
      (part.applyDynamic("__getitem__")(0).as[String], part.applyDynamic("__getitem__")(1).as[Int])
    require(parts.nonEmpty, s"no part of the split '${split.fileName}' in ${corpus.repoId}")
    new SyntheticFloorplans(corpus, parts, canvas)

  private[syntheticFloorplansDataset] lazy val module: py.Dynamic =
    PythonModules("synthetic_floorplans", "./syntheticFloorplansDataset/src/main/resources/python")

/** A single split of a [[FloorplanCorpus]]. Use [[SyntheticFloorplans.open]] to create one. */
final class SyntheticFloorplans[W: Label, H: Label, C: Label, Node: Label, Edge: Label] private[syntheticFloorplansDataset] (
    val corpus: FloorplanCorpus,
    /** Every part of the split, by name, and how many plans it holds, in seed order. */
    val parts: Seq[(String, Int)],
    /** The side the drawings are read at, in pixels. */
    val canvas: Int
):
  import SyntheticFloorplans.*

  val numSamples: Int = parts.map(_._2).sum

  /** Every floor plan of the split, once, in seed order. */
  def samples: Iterator[Sample[W, H, C, FloorplanRecord[Node, Edge]]] =
    parts.indices.iterator.flatMap: part =>
      val (images, parsed) = read(part)
      val records = recordsIn(parsed, Axis[Plans] -> parts(part)._2, 0)
      (0 until parts(part)._2).iterator.map: at =>
        val plan = Axis[Plans].at(at)
        val image = drawingsOf(liftPyTensor[(Plans, H, W), UInt8](Jax.jnp.asarray(images.applyDynamic("__getitem__")(py.Dynamic.global.slice(at, at + 1)))), Axis[C])
        Sample(
          image.squeeze(Axis[Plans]),
          FloorplanRecord(
            FloorplanNodes(records.nodeClass.slice(plan), records.startX.slice(plan), records.startY.slice(plan), records.endX.slice(plan), records.endY.slice(plan)),
            FloorplanEdges(records.relationship.slice(plan), records.subject.slice(plan), records.obj.slice(plan))
          )
        )

  /** Batches of floor plans, for as long as they are asked for, on the host: the parts in turn, each
    * cut into whole batches. The plans were generated independently of one another, so reading them
    * in order is already a shuffle.
    *
    * @param afterSteps The batches already taken, which are passed over without being read: a run
    *                   that carries on from a checkpoint reads on where it left off, and the parts
    *                   it passes are not read at all.
    */
  def batches[S: Label](batch: AxisExtent[S], afterSteps: Int): Iterator[Batch[S, W, H, FloorplanRecordBatch[S, Node, Edge]]] =
    val perPart = parts.map(_._2 / batch.size)
    require(perPart.forall(_ > 0), s"a batch of ${batch.size} exceeds a part of ${parts.map(_._2).min} plans")
    val skipped = afterSteps % perPart.sum
    val firstPart = perPart.scanLeft(0)(_ + _).init.lastIndexWhere(_ <= skipped)
    val intoFirst = skipped - perPart.take(firstPart).sum
    Iterator.from(firstPart).flatMap: at =>
      batchesOf(at % parts.size, batch, skipping = if at == firstPart then intoFirst else 0)

  /** The plans of one part in whole batches, in seed order, once: a part that does not cut into
    * whole batches leaves its last plans out.
    *
    * @param skipping The batches passed over without being read.
    */
  def batchesOf[S: Label](part: Int, batch: AxisExtent[S], skipping: Int = 0): Iterator[Batch[S, W, H, FloorplanRecordBatch[S, Node, Edge]]] =
    val (images, parsed) = read(part)
    val starts = (0 until parts(part)._2 / batch.size).map(_ * batch.size).drop(skipping)
    starts.iterator.map: from =>
      val pixels = images.applyDynamic("__getitem__")(py.Dynamic.global.slice(from, from + batch.size))
      Batch(liftPyTensor[(S, H, W), UInt8](pixels), recordsIn(parsed, batch, from))

  /** The seed of every plan of a part, in seed order: what names a plan in every dataset made from
    * the same generator.
    */
  def seeds(part: Int): Seq[Int] = module.seeds(corpus.repoId, parts(part)._1).as[Seq[Int]]

  override def toString: String = s"SyntheticFloorplans(${corpus.repoId}, plans=$numSamples, parts=${parts.size}, canvas=$canvas)"

  /** A part's drawings, memory mapped, and its records, parsed on the host: each read the first time
    * it is asked for and kept. Training comes back to every part many times, and parsing a part's
    * records takes far longer than training on them.
    */
  private final class Part(name: String):
    lazy val drawings: py.Dynamic = module.drawings(corpus.repoId, name, canvas)
    lazy val records: py.Dynamic = module.records(corpus.repoId, name, corpus.storedSide, corpus.maxNodes, corpus.maxRelationships,
      FloorplanClass.values.toSeq.map(_.recordName).toPythonCopy, FloorplanRelationship.values.toSeq.map(_.recordName).toPythonCopy)

  private val held: IndexedSeq[Part] = parts.map((name, _) => Part(name)).toIndexedSeq

  private def read(part: Int): (py.Dynamic, py.Dynamic) = (held(part).drawings, held(part).records)

  /** The records of the plans from `from` on, cut from the parsed ones. */
  private def recordsIn[S: Label](parsed: py.Dynamic, rows: AxisExtent[S], from: Int): FloorplanRecordBatch[S, Node, Edge] =
    val taken = py.Dynamic.global.slice(from, from + rows.size)
    def cut(at: Int) = parsed.applyDynamic("__getitem__")(at).applyDynamic("__getitem__")(taken)
    FloorplanRecordBatch(
      nodeClass = liftPyTensor[(S, Node), Int32](cut(0)),
      startX = liftPyTensor[(S, Node), Float32](cut(1)),
      startY = liftPyTensor[(S, Node), Float32](cut(2)),
      endX = liftPyTensor[(S, Node), Float32](cut(3)),
      endY = liftPyTensor[(S, Node), Float32](cut(4)),
      relationship = liftPyTensor[(S, Edge), Int32](cut(5)),
      subject = liftPyTensor[(S, Edge), Int32](cut(6)),
      obj = liftPyTensor[(S, Edge), Int32](cut(7))
    )
